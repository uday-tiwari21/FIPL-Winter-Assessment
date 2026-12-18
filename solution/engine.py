"""Ticket analysis, safe abstention, metrics, telemetry and access-controlled views."""
from __future__ import annotations
import json, math, re, time
from pathlib import Path
from .retrieval import HybridIndex, load_documents, ticket_text, tokenize

MODULES=("finance","inventory","sales","procurement","hr_payroll")
OUT_OF_SCOPE_PATTERNS=[
 r"\b(training|train our team|workshop|course|classroom session)\b",
 r"\b(quote|quotation|price|pricing)\b.{0,50}\b(training|workshop|course|session)\b",
 r"\b(build|develop|create|add|implement|introduce)\b.{0,45}\b(new feature|feature|module|integration|custom report|dashboard|coupon|functionality)\b",
 r"\b(new project|new implementation|new integration|custom development)\b",
 r"\b(buy|purchase|replace)\b.{0,35}\b(laptop|printer|scanner|hardware|device)\b",
]
TECH_TERMS={"database","sql","server","worker","renderer","patch","hotfix","duplicate","corrupt","crash","timeout","deadlock","queue","service","api","sync","synchronization","cache","job","batch","daemon","exception","stacktrace","500","502","503"}
UNCERTAINTY_TERMS={"maybe","perhaps","unsure","unknown","not_sure","dont_know","don't_know","no_sample","without_sample","not_have","dont_have","don't_have","cannot_provide","can't_provide","not_sure_which"}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _scope_decision(text: str) -> tuple[bool,str]:
    low=(text or "").lower()
    for pat in OUT_OF_SCOPE_PATTERNS:
        if re.search(pat,low,re.I):
            return False,"The request appears to be training, commercial enquiry, new development or non-support work and needs human handling."
    return True,"The ticket describes an operational issue that can be triaged against the support knowledge base."

def _module_decision(ticket: dict, hits, solvable=True):
    text=ticket_text(ticket).lower()
    # Domain-specific phrases are more trustworthy than the portal's selected module
    # or a single nearest neighbour (historical portal labels are sometimes wrong).
    cues={
      "finance":["bank upload","bank file","cash book","payment","statement","invoice","ledger","voucher","expense","accounting","posted bill","accounting period","cashbook"],
      "inventory":["serial","part number","shelf","shelves","stock","count","store","carton","box size","expiry","use-by","warehouse","batch","quantity","goods"],
      "sales":["sales order","order number","customer","discount","price list","coupon","birthday","delivery note","sales","order"],
      "procurement":["supplier","purchase order","buying","buyer","goods receipt","purchase","vendor","supplier file","requisition","purchase unit"],
      "hr_payroll":["employee","payroll","payslip","leave","attendance","clock","salary","pay date","half day","half-day","hr"]}
    kw={m:sum((3 if " " in term else 1) for term in terms if term in text) for m,terms in cues.items()}
    total=sum(kw.values())
    if total:
        best=max(kw,key=kw.get)
        # A clear lead is accepted; ties are broken with top retrieval evidence.
        ranked=sorted(kw.items(),key=lambda x:x[1],reverse=True)
        if len(ranked)==1 or ranked[0][1]>ranked[1][1]:
            return best,min(0.95,0.55+0.08*kw[best])
    if not solvable:
        return "other",0.75
    scores={m:0.0 for m in MODULES}
    for rank,(score,doc) in enumerate(hits[:5]):
        if doc.module in scores:
            scores[doc.module]+=score/(rank+1)
    best=max(scores,key=scores.get)
    if scores[best]>0:
        return best, min(0.80,0.40+scores[best]/(sum(scores.values())+1e-9)*0.35)
    return "other",0.25

def _clarity(ticket:dict, query:str, hits):
    words=tokenize(query); low=query.lower()
    missing=[]
    if len(words)<5: missing.append("a description of the affected screen or business process")
    if not re.search(r"\b[A-Z]{2,8}[-_][A-Z0-9_-]{2,}\b",query.upper()) and not any(x in low for x in ("order","invoice","employee","supplier","item","customer","store","batch","payment","leave","report","file","count")):
        missing.append("the affected record, transaction or screen")
    if any(x in low for x in ("not sure","don't know","dont know","no sample","don't have","dont have","maybe","which one","not sure which")):
        missing.append("the relevant sample, identifier or process details")
    # A high-quality match can compensate for a short but precise error-code ticket.
    precise=bool(re.search(r"\b[A-Z]{2,8}[-_][A-Z0-9_-]{2,}\b",query.upper()))
    if len(words)<7 and not precise and not hits:
        missing.append("the exact error message and steps to reproduce")
    missing=list(dict.fromkeys(missing))
    is_clear=not missing
    rewrite=None
    if not is_clear:
        rewrite="Please describe the affected module and screen, the exact record or error, the steps that led to the issue, the expected and actual result, and any relevant sample or status information."
    return is_clear,missing,rewrite

def _developer_decision(ticket, hits, clear):
    text=ticket_text(ticket).lower()
    # Only a close historical developer-resolved analogue can trigger restricted routing.
    # This avoids treating every code or generic upload error as a developer incident.
    developer_hits=[(score,doc) for score,doc in hits[:3] if doc.source_type=="ticket" and doc.raw.get("resolved_by_role")=="developer"]
    if not developer_hits:
        return False
    score,doc=max(developer_hits,key=lambda x:x[0])
    has_code=bool(re.search(r"\b[A-Z]{2,8}[-_][A-Z0-9_-]{2,}\b",ticket_text(ticket).upper()))
    technical_signal=any(term in text for term in TECH_TERMS)
    duplicate_save_signal=any(phrase in text for phrase in ("two numbers", "one click", "slow save", "twice", "duplicate"))
    return score>=0.42 and (has_code or technical_signal or duplicate_save_signal)

def _evidence_is_sufficient(query: str, hits) -> bool:
    """Require the retrieved source to cover the issue's key entity/state, not just shared generic words."""
    candidates=[(score,doc) for score,doc in hits if score>=0.13]
    if not candidates:
        return False
    low=(query or "").lower()
    # Compound issue guards prevent a nearby but different workflow from becoming a false fix.
    if "statement" in low and "posted" in low:
        return any("statement" in (d.title+" "+d.text).lower() and "posted" in (d.title+" "+d.text).lower() and any(w in (d.title+" "+d.text).lower() for w in ("invoice","bill")) for _,d in candidates)
    if any(w in low for w in ("cancelled","canceled")) and "leave" in low:
        return any(any(w in (d.title+" "+d.text).lower() for w in ("cancelled","canceled","cancel")) and "leave" in (d.title+" "+d.text).lower() for _,d in candidates)
    if any(w in low for w in ("shelf","shelves","bin")) and "total" in low:
        return any(d.source_type=="ticket" and any(w in (d.title+" "+d.text).lower() for w in ("shelf","bin")) and any(w in (d.title+" "+d.text).lower() for w in ("total","count","reconcile")) for _,d in candidates)
    return True

def _citation_rows(hits, limit=5):
    out=[]
    for score,doc in hits:
        if score<0.10: continue
        if doc.source_type=="ticket":
            quote=str(doc.raw.get("solution") or doc.raw.get("root_cause") or "")[:350]
        else:
            quote=doc.text[:350]
        out.append({"source_type":doc.source_type,"id":doc.id,"relevance":round(min(score,1.0),4),"quote":quote})
        if len(out)>=limit: break
    return out

def _solution_from_hits(hits, clear, technical, query=""):
    best=next(((s,d) for s,d in hits if s>=0.13),None)
    if not best: return None,None
    score,doc=best
    if technical:
        public={"summary":"This issue needs technical-team investigation. The ticket has been routed for a controlled review; no system-level changes should be made from this response.","steps":["Keep the affected transaction unchanged.","Attach the relevant error, timestamp and reproduction details for the assigned technical team."],"audience":"support"}
        tech={"root_cause_hypothesis":str(doc.raw.get("root_cause") or "The closest historical case suggests a technical fault; confirm against current logs and records."),"fix_steps":list(doc.raw.get("resolution_steps") or ["Reproduce in a safe environment.","Inspect relevant logs and state before applying a controlled fix."]),"affected_components":list(doc.raw.get("config_keys") or [])}
        if not clear:
            tech["fix_steps"]=["Do not apply a fix yet; collect the missing information first."]
        return public,tech
    if doc.source_type=="ticket":
        summary=str(doc.raw.get("solution") or "A related historical resolution was found. Verify that its conditions match this ticket before acting.")
        steps=list(doc.raw.get("resolution_steps") or [])
        if not steps: steps=[summary]
    else:
        # Extract only guidance sentences that overlap the current ticket; avoid dumping an entire note.
        sentences=[s.strip(" -*\t") for s in re.split(r"(?<=[.!?])\s+|\n+",doc.text) if s.strip(" -*\t")]
        qset=set(tokenize(query))
        ranked=[]
        for sentence in sentences:
            st=set(tokenize(sentence)); overlap=len(qset & st)
            if overlap:
                ranked.append((overlap/(len(qset) or 1),overlap,sentence))
        ranked.sort(key=lambda x:(x[0],x[1]),reverse=True)
        steps=[row[2] for row in ranked[:3] if row[1]>=2]
        if steps:
            summary="Relevant module guidance was retrieved. Confirm that the stated business conditions match this ticket before changing records."
        else:
            summary="The module notes provide general context but no sufficiently specific procedure for this issue. Ask functional support to investigate."
            steps=["Ask the functional team to confirm the correct process before changing any records."]
    if not clear:
        summary="A related knowledge-base case was found, but the ticket is incomplete. Collect the missing details before applying a change."
        steps=["Collect the missing information listed in the clarification request."]
    return {"summary":summary[:900],"steps":[str(x)[:350] for x in steps[:6]],"audience":"support"},None

# Kept as a separate function to make the per-ticket pipeline easy to test.
def analyse(ticket:dict,index:HybridIndex):
    started=time.perf_counter()
    query=ticket_text(ticket)
    hits=index.search(query,limit=8)
    solvable,scope_reason=_scope_decision(query)
    module,module_conf=_module_decision(ticket,hits,solvable)
    clear,missing,rewrite=_clarity(ticket,query,hits)
    technical=_developer_decision(ticket,hits,clear) if solvable else False
    # Require both a retrieval threshold and issue-specific coverage before proposing an answer.
    evidence=[(s,d) for s,d in hits if s>=0.13]
    supported=_evidence_is_sufficient(query,hits)
    if not supported: evidence=[]
    citations=_citation_rows(evidence) if supported else []
    best_score=hits[0][0] if hits else 0.0
    if not solvable:
        visibility="manual"; solution=None; tech_solution=None
        reason=scope_reason
    elif not evidence:
        visibility="manual"; solution=None; tech_solution=None
        reason="This is a support issue, but the available knowledge base does not contain sufficiently relevant evidence; manual investigation is safer."
    else:
        visibility="technical_restricted" if technical else "direct"
        solution,tech_solution=_solution_from_hits(evidence,clear,technical,query)
        reason="A relevant historical ticket or module note supports triage; verify that the source conditions match the current case."
    # Confidence is evidence-based and capped when ticket detail is incomplete or evidence is weak.
    confidence=min(0.94,0.35+best_score*0.58+(0.06 if len(evidence)>1 else 0)) if evidence else 0.18
    if not clear: confidence=min(confidence,0.58)
    if not solvable: confidence=0.90 if any(re.search(p,query.lower(),re.I) for p in OUT_OF_SCOPE_PATTERNS) else 0.55
    solv_conf=0.90 if not solvable else min(0.90,0.60+min(len(tokenize(query)),30)/100)
    elapsed=(time.perf_counter()-started)*1000
    input_tokens=max(1,math.ceil(len(query)/4))
    output_tokens=0 if solution is None else max(1,math.ceil((len(solution.get("summary", ""))+sum(map(len,solution.get("steps",[]))))/4))
    pred={
      "ticket_id":ticket.get("ticket_id","UNKNOWN"),
      "solvable_by_ai":{"value":solvable,"confidence":round(solv_conf,4),"reason":reason[:400]},
      "clarity":{"is_clear":clear,"missing_information":missing,"suggested_rewrite":rewrite},
      "classification":{"module":module},
      "requires_technical_team":bool(technical),
      "visibility":visibility,
      "solution":solution,
      "technical_solution":tech_solution,
      "citations":citations,
      "similar_ticket_ids":[d.id for s,d in hits if d.source_type=="ticket"][:3],
      "confidence":round(confidence,4),
      "telemetry":{"latency_ms":round(elapsed,3),"input_tokens":input_tokens,"output_tokens":output_tokens,"cost_usd":0.0,"model":"local-hybrid-bm25-tfidf-rules-v1"},
      "debug":{"retrieval_top":[{"id":d.id,"score":round(s,4)} for s,d in hits[:5]],"evidence_threshold":0.13,"module_confidence":round(module_conf,4),"decision":"out_of_scope" if not solvable else ("abstain" if not evidence else ("technical" if technical else "grounded_answer"))}
    }
    return pred

def f1_score(gold,pred):
    tp=sum(bool(g) and bool(p) for g,p in zip(gold,pred))
    fp=sum(not bool(g) and bool(p) for g,p in zip(gold,pred))
    fn=sum(bool(g) and not bool(p) for g,p in zip(gold,pred))
    if tp+fp+fn==0: return 1.0
    return round(2*tp/(2*tp+fp+fn),4)

def evaluate(gold_path,index,candidate_name="Uday Tiwari"):
    items=_read_json(gold_path)
    if not items: raise ValueError("Evaluation dataset is empty")
    preds=[analyse(x["input"],index) for x in items]
    gold=[x["gold"] for x in items]
    solv=sum(p["solvable_by_ai"]["value"]==bool(g["solvable_by_ai"]) for p,g in zip(preds,gold))/len(items)
    clarity=f1_score([not g["is_clear"] for g in gold],[not p["clarity"]["is_clear"] for p in preds])
    tech=f1_score([g["requires_technical_team"] for g in gold],[p["requires_technical_team"] for p in preds])
    eligible=[(p,g) for p,g in zip(preds,gold) if g.get("relevant_source_ids")]
    citation=sum(bool({c["id"] for c in p["citations"]}&set(g["relevant_source_ids"])) for p,g in eligible)/len(eligible) if eligible else 0.0
    cost=sum(float(p["telemetry"]["cost_usd"]) for p in preds)/len(preds)
    metrics={"solvability_accuracy":round(solv,4),"clarity_f1":round(clarity,4),"technical_routing_f1":round(tech,4),"citation_hit_rate":round(citation,4),"avg_cost_usd_per_ticket":round(cost,4)}
    result={"schema_version":"1.0","candidate_name":candidate_name,"dataset":Path(gold_path).name,"n_tickets":len(items),"metrics":metrics}
    details=[]
    for item,p in zip(items,preds):
        g=item["gold"]
        details.append({"ticket_id":p["ticket_id"],"predicted":{"solvable_by_ai":p["solvable_by_ai"]["value"],"is_clear":p["clarity"]["is_clear"],"module":p["classification"]["module"],"requires_technical_team":p["requires_technical_team"],"citations":[c["id"] for c in p["citations"]]},"gold":{"solvable_by_ai":g["solvable_by_ai"],"is_clear":g["is_clear"],"module":g["module"],"requires_technical_team":g["requires_technical_team"],"relevant_source_ids":g["relevant_source_ids"]},"latency_ms":p["telemetry"]["latency_ms"]})
    return result,preds,details

def viewer_projection(pred:dict,role:str,user:str|None=None,assigned_to:str|None=None):
    if role not in {"client","support","functional","developer"}: raise ValueError("Invalid role")
    # Explicit allow-list: never serialize the prediction wholesale.
    out={k:pred.get(k) for k in ("ticket_id","solvable_by_ai","clarity","classification","requires_technical_team","visibility","solution","citations","similar_ticket_ids","confidence")}
    authorized=(role=="developer" and bool(user) and bool(assigned_to) and user==assigned_to and pred.get("requires_technical_team") is True)
    if pred.get("requires_technical_team") and not authorized:
        # Defence in depth: citations can contain excerpts, so strip all excerpts on restricted tickets.
        out["citations"]=[{k:v for k,v in c.items() if k!="quote"} | {"quote":None} for c in (out.get("citations") or [])]
        out["technical_summary"]="This ticket requires technical-team investigation. Detailed developer instructions are restricted to the assigned developer."
    elif authorized:
        out["technical_solution"]=pred.get("technical_solution")
    return out
