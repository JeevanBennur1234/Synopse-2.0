import { useState } from "react";
import { ScanLine, MapPin } from "lucide-react";

const percent = value => typeof value === "number" ? Math.round(value * 100) + "%" : "Unavailable";
const labels = { gstin: "GSTIN", supplier_gstin: "Supplier GSTIN", buyer_gstin: "Buyer GSTIN",
  total: "Grand total", ifsc: "IFSC", cgst: "CGST", sgst: "SGST", igst: "IGST", utgst: "UTGST" };
const label = key => labels[key] || key.replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
const columns = {description:"Item", hsn_sac:"HSN / SAC", quantity:"Qty", unit:"Unit", unit_price:"Rate", discount:"Discount", tax_rate:"Tax rate", amount:"Amount"};
const money = ["subtotal","discount","shipping","cgst","sgst","igst","utgst","cess","round_off","total"];
const statuses = { passed:["Passed","text-emerald-800 bg-emerald-50"], suspicious:["Mismatch","text-red-800 bg-red-50"],
  inconclusive:["Could not verify","text-amber-900 bg-amber-50"], error:["Check failed","text-amber-900 bg-amber-50"] };

function Locate({loc, onLocate, children}) {
  const [x,y,w,h] = loc?.bbox || [loc?.x,loc?.y,loc?.w,loc?.h];
  if (!onLocate || !(w>0 && h>0)) return <span>{children}</span>;
  return <button type="button" className="text-left text-sky-800 hover:underline focus-visible:ring-2"
    title={"Locate on page " + (loc.page+1)} onClick={() => onLocate({page:loc.page,x,y,w,h})}>
    <MapPin className="inline w-3.5 h-3.5 mr-1" aria-hidden="true"/>{children}</button>;
}

export function Items({result, onLocate}) {
  const rows = result.line_items || [];
  const keys = Object.keys(columns).filter(k => rows.some(row => row[k] != null));
  return <div className="space-y-2">
    <p className="font-semibold">Line items · {rows.length} extracted</p>
    {result.table_status && <p className="text-slate-600">Table extraction · {result.table_status}</p>}
    {!rows.length ? <p>No item rows available. Check the original if it contains a table.</p> :
    <div className="overflow-x-auto print:overflow-visible">
      <table className="w-full text-xs tabular-nums text-right">
        <thead className="bg-slate-100 text-slate-600"><tr>{keys.map(k=><th scope="col" key={k} className="p-2 first:text-left">{columns[k]}</th>)}</tr></thead>
        <tbody>{rows.map((row,i)=><tr key={i} className="border-b align-top">
          {keys.map((k,j)=><td key={k} className="p-2 first:text-left">
            {j===0 ? <><Locate loc={row} onLocate={onLocate}>{row[k] || "Row "+(i+1)}</Locate>
              <small className="block text-slate-500">p. {row.page+1} · {row.status}</small></> : row[k] ?? "—"}
          </td>)}
        </tr>)}</tbody>
      </table>
    </div>}
  </div>;
}

export function Verification({result, onLocate, page}) {
  const [tab,setTab] = useState("Checks");
  const fields = result.fields || {};
  const locations = result.field_locations || {};
  const checks = (result.findings || []).filter(f => /invoice|tax|gst|ifsc|amount|balance|date/.test(f.name) && f.status !== "not_applicable");
  const tabs = ["Checks","Items","Fields","Text"];
  const keys = Object.keys(fields).filter(k=>!k.startsWith("_") && fields[k]?.length);
  return <section aria-label="Verification workspace" className="bg-white rounded-xl shadow-sm border border-slate-200 text-sm text-slate-800 overflow-hidden">
    <div className="bg-slate-900 text-white p-4">
      <div className="flex items-center justify-between gap-3">
        <h2 className="font-semibold text-base"><ScanLine className="inline mr-2 h-5 w-5 text-teal-300"/>Verification</h2>
        <span className="text-xs text-teal-100">{percent(result.verification_coverage)} coverage</span>
      </div>
      <p className="mt-1 text-xs text-slate-300">Relevant checks with a conclusive result</p>
      {typeof result.verification_coverage === "number" && <div className="h-1 mt-3 rounded bg-slate-700"><div className="h-full rounded bg-teal-300" style={{width:percent(result.verification_coverage)}}/></div>}
    </div>
    <div className="grid grid-cols-4 border-b">{tabs.map(name=>
      <button type="button" key={name} aria-pressed={tab===name} onClick={()=>setTab(name)}
        className={"p-3 text-xs font-semibold "+(tab===name?"bg-teal-50 text-teal-900 border-b-2 border-teal-700":"text-slate-600 hover:bg-slate-50")}>{name}</button>)}</div>
    <div key={tab} className="p-4 space-y-4 max-h-[65vh] overflow-auto break-words">
      {tab==="Checks" && <>
        {!!result.manual_review_reasons?.length && <div className="p-3 bg-amber-50 rounded-lg text-amber-950">
          <h3 className="font-semibold">Why review is needed</h3>
          <ul className="list-disc pl-4 space-y-1 mt-2 text-xs">{result.manual_review_reasons.map((reason,i)=><li key={i}>{reason}</li>)}</ul>
        </div>}
        <dl className="tabular-nums">{money.filter(k=>fields[k]?.length).map(k=>
          <div key={k} className={"flex justify-between gap-4 py-2 border-b "+(k==="total"?"font-bold":"")}>
            <dt>{label(k)}</dt><dd className="text-right">{fields[k].map((v,i)=>
              <div key={i}><Locate onLocate={onLocate} loc={locations[k]?.find(l=>l.value===v)}>{v}</Locate></div>)}</dd>
          </div>)}</dl>
        {!checks.length && <p>No applicable financial checks reported.</p>}
        {checks.map((f,i)=>{
          const [name,style]=statuses[f.status] || ["Unavailable","bg-slate-100"];
          return <article key={i}><div className="flex flex-wrap gap-2 justify-between items-center">
            <h3 className="font-semibold">{label(f.name)}</h3><span className={"text-xs rounded px-2 py-1 "+style}>{name}</span>
          </div><p className="mt-1 text-xs leading-5 text-slate-600">{f.evidence}</p></article>;
        })}
      </>}
      {tab==="Items" && <Items result={result} onLocate={onLocate}/>}
      {tab==="Fields" && <>
        <p className="text-xs text-slate-600">Select a pinned reading to locate it. Confidence describes OCR quality only.</p>
        {!keys.length && <p>No fields extracted.</p>}
        {keys.map(k=><article className="border-b pb-3" key={k}>
          <h3 className="font-semibold">{label(k)}</h3>
          {fields[k].map((v,i)=>{
            const matches=(locations[k]||[]).filter(l=>l.value===v || l.raw_value===v);
            return matches.length ? matches.map((loc,j)=><div key={i+"-"+j} className="mt-2">
              <Locate onLocate={onLocate} loc={loc}>{loc.raw_value ?? v}</Locate>
              <p className="text-xs text-slate-600">Page {loc.page+1} · {loc.status || "Extracted"} · OCR confidence {percent(loc.confidence)}</p>
              {loc.normalized_value!=null && <p className="text-xs">Normalized · {String(loc.normalized_value)}</p>}
              {!!loc.alternatives?.length && <p className="text-amber-800 text-xs">Alternatives · {loc.alternatives.join(" / ")}</p>}
              {loc.warning && <p className="text-amber-800 text-xs">{loc.warning}</p>}
            </div>) : <p key={i}>{v} · Location unavailable</p>;
          })}
        </article>)}
      </>}
      {tab==="Text" && <><p className="font-medium">Page {(page?.page??0)+1} · {page?.engines_used?.join(" + ") || page?.method}</p>
        <pre className="text-xs leading-5 whitespace-pre-wrap break-all">{page?.text || "No readable text on this page."}</pre></>}
    </div>
  </section>;
}