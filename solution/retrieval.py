"""Dependency-free hybrid retrieval over past tickets and module notes."""
from __future__ import annotations
import math, re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", re.I)
STOP = set("a an the and or but if then than of for to in on at by with from into after before is are was were be been being it its this that these those i we our my me you your they them their as do does did can could would should will may might not no yes have has had get got make made use used using please help need want show tell issue problem system page screen data file record item order customer supplier user employee when where what how why".split())
SYNONYMS = {
 "cant":"cannot", "can't":"cannot", "doesnt":"does_not", "doesn't":"does_not", "wont":"will_not", "won't":"will_not",
 "uploading":"upload", "uploaded":"upload", "imports":"import", "importing":"import", "downloaded":"download", "downloading":"download",
 "bill":"invoice", "bills":"invoice", "slip":"payslip", "salary":"payroll", "wages":"payroll", "staff":"employee",
 "vendor":"supplier", "vendors":"supplier", "goods":"stock", "stocktake":"count", "shelf":"bin", "shelves":"bin",
 "cancelled":"canceled", "voided":"canceled", "void":"canceled", "twice":"duplicate", "doubled":"duplicate",
 "wrong":"incorrect", "missing":"absent", "blank":"empty", "refuses":"reject", "refused":"reject", "stops":"fail", "stopped":"fail",
 "date":"date", "dated":"date", "amount":"rate", "price":"rate", "prices":"rate", "cost":"rate", "part":"item", "parts":"item",
 "po":"purchase_order", "so":"sales_order", "grn":"goods_receipt", "pdf":"pdf", "db":"database", "sql":"database",
 "product":"item", "products":"item", "buying":"purchase", "parts":"item", "part":"item",
}


def tokenize(text: str) -> list[str]:
    raw = TOKEN_RE.findall((text or "").lower())
    out=[]
    for w in raw:
        w=SYNONYMS.get(w,w)
        if w not in STOP and len(w)>1:
            out.append(w)
    return out


def ticket_text(ticket: dict) -> str:
    return " ".join(str(ticket.get(k) or "") for k in ("subject","description","attachments_text"))


def _bm25(query: list[str], docs: list[list[str]], avgdl: float, df: Counter, k1=1.5, b=0.75) -> list[float]:
    scores=[]
    n=len(docs)
    qf=Counter(query)
    for terms in docs:
        tf=Counter(terms); dl=len(terms); score=0.0
        for term,qcount in qf.items():
            freq=tf.get(term,0)
            if not freq: continue
            idf=math.log(1+(n-df.get(term,0)+0.5)/(df.get(term,0)+0.5))
            denom=freq+k1*(1-b+b*dl/(avgdl or 1.0))
            score += idf*(freq*(k1+1)/denom)*min(qcount,2)
        scores.append(score)
    return scores


def _cosine_tfidf(query: list[str], docs: list[list[str]], df: Counter, n: int) -> list[float]:
    qf=Counter(query)
    def weight(tf, term):
        return (1+math.log(tf))* (math.log((n+1)/(df.get(term,0)+1))+1)
    qv={t:weight(c,t) for t,c in qf.items()}
    qnorm=math.sqrt(sum(v*v for v in qv.values())) or 1.0
    out=[]
    for terms in docs:
        tf=Counter(terms); dv={t:weight(c,t) for t,c in tf.items() if t in qv}
        dnorm=math.sqrt(sum(weight(c,t)**2 for t,c in tf.items())) or 1.0
        dot=sum(v*dv.get(t,0) for t,v in qv.items())
        out.append(dot/(qnorm*dnorm))
    return out

@dataclass
class Document:
    id: str
    source_type: str
    module: str
    title: str
    text: str
    raw: dict

class HybridIndex:
    def __init__(self, documents: list[Document]):
        self.documents=documents
        self.terms=[tokenize(d.title+" "+d.text) for d in documents]
        self.df=Counter(t for row in self.terms for t in set(row))
        self.avgdl=sum(map(len,self.terms))/max(1,len(self.terms))

    def search(self, query: str, limit: int=8) -> list[tuple[float,Document]]:
        q=tokenize(query)
        if not q: return []
        bm=_bm25(q,self.terms,self.avgdl,self.df)
        cos=_cosine_tfidf(q,self.terms,self.df,len(self.terms))
        qset=set(q); rows=[]
        # Exact identifier matches are strong evidence, but never sufficient by themselves for a fix.
        qraw=(query or "").lower()
        for i,d in enumerate(self.documents):
            dset=set(self.terms[i])
            overlap=len(qset & dset)/max(1,len(qset))
            code_terms=[x for x in re.findall(r"\b[A-Z]{2,8}[-_][A-Z0-9_-]{2,}\b",query.upper())]
            dtext=(d.title+" "+d.text).upper()
            code_bonus=0.18 if any(c in dtext for c in code_terms) and code_terms else 0.0
            phrase_bonus=0.04 if len(qset)>1 and any(" ".join(q[j:j+2]) in " ".join(self.terms[i]) for j in range(len(q)-1)) else 0.0
            supplier_item_bonus=0.10 if {"supplier","item"}.issubset(qset) and {"supplier","item"}.issubset(dset) else 0.0
            # Stable normalized blend: BM25 is min-max normalized for this query.
            bmax=max(bm) if bm else 0.0
            bnorm=bm[i]/bmax if bmax else 0.0
            score=0.52*bnorm+0.33*cos[i]+0.15*overlap+code_bonus+phrase_bonus+supplier_item_bonus
            if score>0: rows.append((min(score,1.0),d))
        rows.sort(key=lambda x:(x[0],x[1].id),reverse=True)
        return rows[:limit]


def load_documents(root: Path, past_tickets_path: Path | None = None) -> list[Document]:
    import json
    base=root/"data"
    source_path=Path(past_tickets_path) if past_tickets_path is not None else base/"tickets"/"past_tickets.json"
    past=json.loads(source_path.read_text(encoding="utf-8"))
    docs=[]
    for row in past:
        content=" ".join(str(row.get(k) or "") for k in ("subject","description","attachments_text","root_cause","solution","resolution_steps","error_codes","config_keys"))
        docs.append(Document(row["ticket_id"],"ticket",row.get("module") or "other",row.get("subject") or "",content,row))
    for path in sorted((base/"modules").glob("*.txt")):
        module=path.stem
        docs.append(Document("MOD-"+module.upper(),"module_note",module,path.stem.replace("_"," "),path.read_text(encoding="utf-8"),{"path":str(path)}))
    return docs
