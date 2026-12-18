from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from .retrieval import HybridIndex, load_documents
from .engine import analyse, evaluate, viewer_projection

ROOT=Path(__file__).resolve().parents[1]

def _index(tickets_path: str):
    p=Path(tickets_path)
    if not p.exists(): raise FileNotFoundError(f"Knowledge-base tickets not found: {p}")
    docs=load_documents(ROOT,p)
    # The index is deterministic and rebuilt from the selected source file and module notes.
    import hashlib
    payload={"version":1,"ticket_count":sum(d.source_type=="ticket" for d in docs),"module_note_count":sum(d.source_type=="module_note" for d in docs),"sources":[d.id for d in docs],"source_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"retrieval":"BM25 + TF-IDF cosine + token coverage + exact identifier boost"}
    out=ROOT/"artifacts"/"knowledge_index.json"; out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    return payload

def _fallback(ticket, error):
    return {"ticket_id":ticket.get("ticket_id","UNKNOWN"),"solvable_by_ai":{"value":False,"confidence":0.0,"reason":"Ticket processing failed validation; routed for manual review."},"clarity":{"is_clear":False,"missing_information":["valid ticket details"],"suggested_rewrite":"Please resubmit the ticket with its ticket ID, subject and description."},"classification":{"module":"other"},"requires_technical_team":False,"visibility":"manual","solution":None,"technical_solution":None,"citations":[],"similar_ticket_ids":[],"confidence":0.0,"telemetry":{"latency_ms":0.0,"input_tokens":0,"output_tokens":0,"cost_usd":0.0,"model":"local-hybrid-bm25-tfidf-rules-v1"},"debug":{"decision":"safe_fallback","error_type":type(error).__name__}}

def main():
    ap=argparse.ArgumentParser(prog="python -m solution",description="Evidence-first ERP support ticket assistant")
    sub=ap.add_subparsers(dest="command",required=True)
    p=sub.add_parser("index"); p.add_argument("--tickets",required=True)
    p=sub.add_parser("predict"); p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    p=sub.add_parser("evaluate"); p.add_argument("--gold",required=True); p.add_argument("--out",required=True)
    p=sub.add_parser("view"); p.add_argument("--predictions",required=True); p.add_argument("--ticket-id",required=True); p.add_argument("--role",required=True,choices=["client","support","functional","developer"]); p.add_argument("--user"); p.add_argument("--assigned-to")
    args=ap.parse_args()
    if args.command=="index":
        result=_index(args.tickets); print(f"Indexed {result['ticket_count']} past tickets and {result['module_note_count']} module notes.")
        return
    docs=load_documents(ROOT); index=HybridIndex(docs)
    if args.command=="predict":
        inputs=[]
        with Path(args.input).open(encoding="utf-8") as f:
            for line_no,line in enumerate(f,1):
                if not line.strip(): continue
                try:
                    ticket=json.loads(line)
                    if not isinstance(ticket,dict): raise ValueError("Each JSONL row must be an object")
                    inputs.append(ticket)
                except Exception as e:
                    inputs.append({"ticket_id":f"T-0000{line_no}","subject":"Invalid ticket input","description":"" ,"_parse_error":str(e)})
        out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
        with out.open("w",encoding="utf-8") as f:
            for ticket in inputs:
                try:
                    if ticket.get("_parse_error"): raise ValueError(ticket["_parse_error"])
                    pred=analyse(ticket,index)
                except Exception as e: pred=_fallback(ticket,e)
                f.write(json.dumps(pred,ensure_ascii=False)+"\n")
        print(f"Wrote {len(inputs)} predictions to {out}")
    elif args.command=="evaluate":
        result,preds,details=evaluate(args.gold,index)
        out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2),encoding="utf-8")
        # Diagnostic file is deliberately outside submission/; metrics remain the exact five required values.
        detail_path=ROOT/"artifacts"/"evaluation_details.json"; detail_path.parent.mkdir(exist_ok=True); detail_path.write_text(json.dumps(details,indent=2),encoding="utf-8")
        print(json.dumps(result,indent=2)); print(f"Per-ticket diagnostics: {detail_path.relative_to(ROOT)}")
    elif args.command=="view":
        rows=[json.loads(x) for x in Path(args.predictions).read_text(encoding="utf-8").splitlines() if x.strip()]
        pred=next((x for x in rows if x.get("ticket_id")==args.ticket_id),None)
        if pred is None: raise SystemExit(f"Ticket not found: {args.ticket_id}")
        print(json.dumps(viewer_projection(pred,args.role,args.user,args.assigned_to),indent=2,ensure_ascii=False))

if __name__=="__main__": main()
