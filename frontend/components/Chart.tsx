'use client';
import {useEffect,useRef,useState} from 'react';
export default function Chart({data,xTitle,yTitle}:{data:Record<string,unknown>[],xTitle:string,yTitle:string}){
 const ref=useRef<HTMLDivElement>(null); const [failed,setFailed]=useState(false);
 useEffect(()=>{let cancelled=false;const el=ref.current;let clean:(()=>void)|undefined;if(!el)return;import('plotly.js-dist-min').then(({default:P})=>{if(cancelled)return;clean=()=>P.purge(el);return P.react(el,data,{autosize:true,paper_bgcolor:'transparent',plot_bgcolor:'transparent',font:{color:'#9aabc1',size:11},margin:{l:52,r:20,t:15,b:48},xaxis:{title:xTitle,gridcolor:'#223049',zerolinecolor:'#30415b'},yaxis:{title:yTitle,gridcolor:'#223049',zerolinecolor:'#30415b'},legend:{orientation:'h',y:1.12},showlegend:data.length>1},{responsive:true,displaylogo:false,displayModeBar:false});}).catch(()=>{if(!cancelled)setFailed(true)});return()=>{cancelled=true;clean?.()};},[data,xTitle,yTitle]);
 return <>{failed&&<p>Chart unavailable. Download the report JSON for source values.</p>}<div ref={ref} className="chart" aria-label={`${yTitle} versus ${xTitle}`}/></>;
}
