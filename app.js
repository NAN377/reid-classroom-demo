"use strict";
const $=id=>document.getElementById(id);
const pack=window.samples||synthetic(), labels={mix:"融合特征",deep:"ResNet-50",color:"分区颜色"};
let gallery=pack.g, query=pack.q[0], rows=[], online=false, timeout;
function note(text){
  $("notice").textContent=text; $("notice").hidden=false; clearTimeout(timeout);
  timeout=setTimeout(()=>$("notice").hidden=true,4000);
}
function canvas(w=128,h=256){
  const c=document.createElement("canvas"); c.width=w;c.height=h;return c;
}
async function prepare(item){
  if(item.color) return;
  const img=new Image();img.src=item.src;await img.decode();
  const c=canvas(); c.getContext("2d").drawImage(img,0,0,128,256);
  Object.assign(item,describe(c));
}
async function fromFile(file,id){
  if(!file||!["image/png","image/jpeg","image/webp"].includes(file.type)||file.size>8*1024*1024)
    throw Error("请选择不超过 8 MB 的 JPG、PNG 或 WebP 图片。");
  const img=await createImageBitmap(file).catch(()=>{throw Error("图片损坏或格式不支持。")});
  const c=canvas(); c.getContext("2d").drawImage(img,0,0,128,256);img.close();
  const item={id,src:c.toDataURL(),...describe(c)};
  if(online){
    const blob=await new Promise(resolve=>c.toBlob(resolve,"image/png"));
    const resp=await fetch("/api/encode",{method:"POST",body:blob}).catch(()=>null);
    if(!resp?.ok)throw Error("本地推理服务已断开，请重启或使用离线版。");
    Object.assign(item,await resp.json());
  }
  return item;
}
function drawHeat(){
  const deep=$("method").value!=="color", heat=deep?query.heat:query.edge;
  const miniature=canvas(8,16), m=miniature.getContext("2d");
  heat.forEach((v,i)=>{
    m.fillStyle="hsl("+(235-v*.92)+",100%,50%)";m.fillRect(i%8,i>>3,1,1);
  });
  const ctx=$("map").getContext("2d");
  ctx.drawImage($("input"),0,0,128,256);
  ctx.globalAlpha=.57;ctx.drawImage(miniature,0,0,128,256);ctx.globalAlpha=1;
  $("heatname").textContent=deep?"深度响应":"边缘强度";
}
function picture(x,title){
  const figure=document.createElement("figure"), img=new Image(), cap=document.createElement("figcaption");
  img.src=x.src;img.alt=title;cap.textContent=title;figure.append(img,cap);return figure;
}
function compare({item,score},n){
  $("compare").replaceChildren(picture(query,"查询 · "+query.id),picture(item,"第 "+n+" 名 · "+item.id));
  $("explain").textContent="余弦相似度 "+score.toFixed(4)+"　"+(gallery===pack.g&&query.target?
    (query.target===item.id?"与样例配对编号一致":"与样例配对编号不同"):"自定义图片无配对标注");
  $("detail").showModal();
}
function search(){
  const mode=$("method").value, limit=Number($("top").value);
  rows=rank(query,gallery,mode).slice(0,limit);
  $("total").textContent=gallery.length+" 张图库";
  $("info").textContent=labels[mode]+"　/　返回 "+rows.length+" 张　/　相似度不是身份概率";
  $("cards").replaceChildren(...rows.map((row,i)=>{
    const b=document.createElement("button"); b.className="card";
    b.innerHTML='<img alt=""><em></em><div><span></span><b></b></div><i></i>';
    b.querySelector("img").src=row.item.src;
    b.querySelector("em").textContent="#"+(i+1);
    b.querySelector("span").textContent=row.item.id;
    b.querySelector("b").textContent=row.score.toFixed(3);
    b.querySelector("i").style.width=Math.max(0,row.score*100)+"%";
    b.onclick=()=>compare(row,i+1);return b;
  }));
  if($("input").complete&&$("input").naturalWidth) drawHeat();
}
function selectItem(item,preferred){
  query=item;
  const supported=!!query.vec&&gallery.every(x=>x.vec);
  for(const opt of $("method").options)opt.disabled=!supported&&opt.value!=="color";
  $("method").value=supported?(preferred||$("method").value):"color";
  $("qid").textContent=query.id;
  $("input").onload=drawHeat; $("input").src=query.src;
  Array.from($("picker").children).forEach((b,i)=>b.classList.toggle("selected",item===pack.q[i]));
  $("caption").textContent=(gallery!==pack.g?"自定义图库":window.samples?"课程样例":"合成人物样例")+
    (supported?"　/　选择图片即可检索，也可以切换方法对照排名。":"　/　当前使用分区颜色，深度推理需本地服务和匹配的图库特征。");
  search();
}
function analysis(){
  const modes=pack.q[0].vec?["mix","deep","color"]:["color"];
  const percent=v=>(v*100).toFixed(2)+"%";
  const reports=modes.map(mode=>summarize(pack.q,pack.g,mode));
  function table(id,headers,body){
    const line=(r,tag)=>"<tr>"+r.map(v=>"<"+tag+">"+v+"</"+tag+">").join("")+"</tr>";
    $(id).innerHTML=line(headers,"th")+body.map(r=>line(r,"td")).join("");
  }
  $("protocol").textContent=(window.samples?"课程图片按文件名中的编号与相机划分":"合成样例按绘制参数配对")+"，固定使用 "+
    pack.q.length+" 张查询和 "+pack.g.length+" 张候选。自定义上传不参与统计。结果仅用于演示。";
  table("scores",["方法","Rank-1","Rank-5","mAP"],reports.map((r,i)=>[labels[modes[i]],...[r.r1,r.r5,r.map].map(percent)]));
  table("positions",["查询","对应候选",...modes.map(m=>labels[m])],pack.q.map((q,i)=>[q.id,q.target,...reports.map(r=>r.positions[i])]));
}
function tab(stats){
  $("desk").hidden=stats;$("stats").hidden=!stats;
  $("analysis").classList.toggle("active",stats);$("home").classList.toggle("active",!stats);
  document.querySelector(".intro").hidden=stats;
}
async function upload(input,bulk){
  const files=Array.from(input.files);input.value="";if(!files.length)return;
  if(files.length>100)return note("单次最多导入 100 张。");
  document.querySelector("main").inert=true;
  try{
    const items=[];
    for(const file of files){
      note("读取图片 "+(items.length+1)+" / "+files.length);
      items.push(await fromFile(file,bulk?"U"+String(items.length+1).padStart(3,"0"):"上传图"));
    }
    if(bulk)gallery=items;
    selectItem(bulk?query:items[0],online?"mix":null);
    note(bulk?"已替换图库，可点击恢复示例还原。":"已重新检索，当前使用"+labels[$("method").value]);
  }catch(e){note(e.message)}finally{document.querySelector("main").inert=false}
}
function download(){
  const content=["query,rank,candidate,similarity,method",...rows.map((r,i)=>[query.id,i+1,r.item.id,r.score.toFixed(6),$("method").value].join(","))].join("\r\n");
  const a=document.createElement("a");a.download="reid-results.csv";
  a.href=URL.createObjectURL(new Blob(["\ufeff",content],{type:"text/csv;charset=utf-8"}));
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
}
async function init(){
  if(location.hostname==="127.0.0.1"){
    try{online=(await (await fetch("/api/status")).json()).ready===true}catch{}
  }
  await Promise.all([...pack.q,...pack.g].map(prepare));
  $("state").textContent=online?"本地推理服务":"离线模式";
  pack.q.forEach(q=>{
    const b=document.createElement("button"),img=new Image();
    img.src=q.src;img.alt=q.id;b.title=q.id;b.append(img);b.onclick=()=>selectItem(q);$("picker").append(b);
  });
  $("method").onchange=$("top").onchange=search;
  $("search").onclick=()=>{search();note("检索完成，已按相似度排序。")};
  $("home").onclick=()=>tab(false);$("analysis").onclick=()=>{analysis();tab(true)};
  $("upload").onclick=()=>$("file").click();$("file").onchange=()=>upload($("file"),false);
  $("add").onclick=()=>$("gallery").click();$("gallery").onchange=()=>upload($("gallery"),true);
  $("export").onclick=download;$("close").onclick=()=>$("detail").close();
  $("reset").onclick=()=>{gallery=pack.g;$("top").value="10";selectItem(pack.q[0],"mix")};
  selectItem(query,"mix");
}
init().catch(e=>note("加载失败，请解压整个文件夹后再试。"+e.message));
