"use strict";
// Browser preprocessing 1.0-web: Canvas resize differs from Pillow Lanczos.
export function canonicalize(canvas) {
  const {width:w,height:h}=canvas;
  if(w<2||h<2||w*h>4000000) throw Error("Invalid image dimensions");
  const rgba=canvas.getContext("2d").getImageData(0,0,w,h).data;
  const gray=new Uint8Array(w*h), hist=new Uint32Array(256);
  let border=0;
  for(let y=0;y<h;y++) for(let x=0;x<w;x++){
    const i=y*w+x,j=i*4;
    gray[i]=Math.round((299*rgba[j]+587*rgba[j+1]+114*rgba[j+2])/1000);
    if(x===0||y===0||x===w-1||y===h-1){hist[gray[i]]++;border++;}
  }
  let bg=0,n=hist[0];while(n<Math.floor((border+1)/2)&&bg<255)n+=hist[++bg];
  let x0=w,y0=h,x1=0,y1=0,count=0;
  const contrast=new Uint8Array(w*h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const i=y*w+x,v=bg<128?gray[i]-bg:bg-gray[i];
    if(v>=24){contrast[i]=v;count++;x0=Math.min(x,x0);x1=Math.max(x+1,x1);
      y0=Math.min(y,y0);y1=Math.max(y+1,y1);}
  }
  if(count<4||count*100>w*h*85) throw Error("Draw or upload a clear single digit.");
  const crop=document.createElement("canvas");crop.width=x1-x0;crop.height=y1-y0;
  const c=crop.getContext("2d"),img=c.createImageData(crop.width,crop.height);
  for(let y=0;y<crop.height;y++)for(let x=0;x<crop.width;x++){
    const v=contrast[(y+y0)*w+x+x0],i=(y*crop.width+x)*4;
    img.data.set([v,v,v,255],i);
  }
  c.putImageData(img,0,0);
  const small=document.createElement("canvas");small.width=small.height=28;
  const ctx=small.getContext("2d",{alpha:false});ctx.fillStyle="#000";ctx.fillRect(0,0,28,28);
  const scale=20/Math.max(crop.width,crop.height),nw=Math.max(1,Math.round(crop.width*scale)),
    nh=Math.max(1,Math.round(crop.height*scale));
  ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality="high";
  ctx.drawImage(crop,Math.floor((28-nw)/2),Math.floor((28-nh)/2),nw,nh);
  const raw=ctx.getImageData(0,0,28,28).data;
  const pix=Uint8Array.from({length:784},(_,i)=>raw[i*4]);
  let total=0,cx=0,cy=0,minX=28,minY=28,maxX=-1,maxY=-1;
  for(let i=0;i<784;i++)if(pix[i]){const x=i%28,y=Math.floor(i/28),v=pix[i];
    total+=v;cx+=v*x;cy+=v*y;minX=Math.min(minX,x);maxX=Math.max(maxX,x);
    minY=Math.min(minY,y);maxY=Math.max(maxY,y);}
  if(!total)throw Error("Foreground vanished");
  const dx=Math.min(27-maxX,Math.max(-minX,Math.round(13.5-cx/total)));
  const dy=Math.min(27-maxY,Math.max(-minY,Math.round(13.5-cy/total)));
  const out=new Uint8Array(784);
  for(let y=minY;y<=maxY;y++)for(let x=minX;x<=maxX;x++)out[(y+dy)*28+x+dx]=pix[y*28+x];
  return out;
}
export async function imageCanvas(file) {
  if(!file||file.size>5*1024*1024||!["image/png","image/jpeg"].includes(file.type))
    throw Error("Choose PNG or JPEG, up to 5 MiB.");
  // Inspect encoded signature and dimensions before browser decoding.
  const data=new Uint8Array(await file.arrayBuffer());
  const view=new DataView(data.buffer);
  let width=0,height=0;
  if(file.type==="image/png" && data.length>=24 &&
     [137,80,78,71,13,10,26,10].every((v,i)=>data[i]===v) &&
     view.getUint32(8)===13 && view.getUint32(12)===0x49484452){
    width=view.getUint32(16);height=view.getUint32(20);
  } else if(file.type==="image/jpeg" && data[0]===255 && data[1]===216){
    let p=2;
    while(p+4<=data.length){
      if(data[p++]!==255)break;while(data[p]===255)p++;
      const marker=data[p++];if(marker===218||marker===217)break;
      if(p+2>data.length)break;
      const size=view.getUint16(p);if(size<2||p+size>data.length)break;
      if([192,193,194].includes(marker)&&size>=8){height=view.getUint16(p+3);width=view.getUint16(p+5);break;}
      p+=size;
    }
  }
  if(width<2||height<2||width*height>4000000)throw Error("Invalid or oversized image.");
  const bitmap=await createImageBitmap(file);
  try{
    if(bitmap.width*bitmap.height>4000000)throw Error("Image too large");
    const c=document.createElement("canvas");c.width=bitmap.width;c.height=bitmap.height;
    const ctx=c.getContext("2d",{alpha:false});ctx.fillStyle="#fff";ctx.fillRect(0,0,c.width,c.height);
    ctx.drawImage(bitmap,0,0);return c;
  } finally {bitmap.close();}
}
