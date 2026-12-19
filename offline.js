// Small synthetic gallery for a clean checkout without the course photographs.
function synthetic(){
  const coats=["#254c67","#cb665d","#f0d484","#428973","#774a75","#ddd9cd"];
  function person(i,cam,id){
    const c=document.createElement("canvas"); c.width=128;c.height=256;
    const p=c.getContext("2d"), flip=cam===1?-1:1;
    p.fillStyle=cam===1?"#abb9b5":"#bbbab0";p.fillRect(0,0,128,256);
    function line(x,y,X,Y,w,col){p.beginPath();p.strokeStyle=col;p.lineWidth=w;
      p.lineCap="round";p.moveTo(x,y);p.lineTo(X,Y);p.stroke()}
    const coat=coats[i%6], pants=["#213452","#655548","#547e9c","#31313c"][i%4];
    p.translate(64+flip*3,0);p.scale(flip,1);
    for(let s of [-1,1]){
      line(s*12,135,s*(20+i%5),225,21,pants);
      line(s*20,232,s*20+10,232,12,"#1b2531");
      line(s*22,76,s*37,145,14,coat);
    }
    line(0,78,0,128,54,coat);line(0,31,0,41,31,"#c29575");
    line(-8,24,8,24,20,"#302b27");
    if(i%3===1)line(-22,96,22,96,8,"#eeeeeb");
    if(i%3===2)line(-24,67,21,135,7,"#292e3d");
    return {src:c.toDataURL(),id,cam};
  }
  const g=Array.from({length:12},(_,i)=>person(i,2,"G"+(i+1)));
  const q=g.slice(0,6).map((x,i)=>({...person(i,1,"Q0"+(i+1)),target:x.id}));
  return {q,g};
}
