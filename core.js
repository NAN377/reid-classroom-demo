"use strict";
// Six horizontal bands. Emphasize the centre and suppress background edges.
function describe(canvas) {
  const data = canvas.getContext("2d").getImageData(0,0,128,256).data;
  const bins = new Float64Array(6*216), heat = new Float64Array(128);
  for(let y=0;y<256;y++) for(let x=0;x<128;x++){
    const p=4*(128*y+x), weight=Math.sin(Math.PI*(x+.5)/128)**2;
    const ix=Math.floor(y*6/256)*216 + Math.floor(data[p]*6/256)*36+
      Math.floor(data[p+1]*6/256)*6+Math.floor(data[p+2]*6/256);
    bins[ix]+=weight;
    if(x && y) for(let c=p;c<p+3;c++)
      heat[(y>>4)*8+(x>>4)]+=Math.abs(data[c]-data[c-4])+Math.abs(data[c]-data[c-512]);
  }
  const root=bins.map(Math.sqrt), norm=Math.hypot(...root)||1, peak=Math.max(1,...heat);
  return {color:root.map(v=>v/norm), edge:heat.map(v=>255*v/peak)};
}
function cosine(a,b) {
  let dot=0,aa=0,bb=0;
  for(let i=0;i<a.length;i++){dot+=a[i]*b[i];aa+=a[i]**2;bb+=b[i]**2}
  return Math.min(1,dot/(Math.sqrt(aa*bb)||1));
}
function rank(query,gallery,mode) {
  return gallery.map(item=>{
    const color=mode==="deep"?0:cosine(query.color,item.color);
    const deep=mode==="color"?0:cosine(query.vec,item.vec);
    const score=mode==="deep"?deep:mode==="color"?color:(deep+color)/2;
    return {item,score};
  }).sort((a,b)=>b.score-a.score);
}
function summarize(queries,gallery,mode){
  const positions=queries.map(q=>rank(q,gallery,mode).findIndex(x=>x.item.id===q.target)+1);
  if(positions.includes(0)) throw Error("Missing gallery label");
  const mean=fn=>positions.reduce((s,r)=>s+fn(r),0)/positions.length;
  return {positions,r1:mean(r=>r===1),r5:mean(r=>r<=5),map:mean(r=>1/r)};
}
if(typeof module!=="undefined")module.exports={cosine,rank,summarize};

