// Run using node test.cjs. Reads only the project code and optional sample pack.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {cosine,rank,summarize}=require("./core.js");
assert.equal(cosine([2,0],[1,0]),1);
assert.equal(cosine([1,0],[0,1]),0);
assert.equal(cosine([0],[0]),0);
const q={vec:[1,0],color:[0,1],target:"A"};
const g=[{id:"B",vec:[0,1],color:[0,1]},{id:"A",vec:[1,0],color:[1,0]}];
assert.equal(rank(q,g,"color")[0].item.id,"B");
assert.equal(rank(q,g,"deep")[0].item.id,"A");
assert.equal(rank(q,g,"mix")[0].score,.5);
assert.equal(summarize([q],g,"color").map,.5);
assert.equal(summarize([q],g,"deep").r1,1);
assert.throws(()=>summarize([q],[],"mix"));
if(fs.existsSync("samples.js")){
  const {q,g,report}=JSON.parse(fs.readFileSync("samples.js","utf8").trim().slice(15,-1));
  for(const item of [...q,...g]){
    assert.equal(item.vec.length,2048);
    assert.equal(item.heat.length,128);
  }
  for(const item of q)assert.notEqual(item.cam,g.find(x=>x.id===item.target).cam);
  const metrics=summarize(q,g,"deep");
  assert.deepEqual(metrics.positions,report.ranks);
  assert(Math.abs(metrics.map-report.mAP)<1e-6);
  console.log(metrics);
}
console.log("Retrieval tests passed.");
