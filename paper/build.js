const fs=require('fs'),d=require('docx'),c=require('./content.js');
const {Document,Packer,Paragraph,TextRun,ImageRun,Table,TableRow,TableCell,WidthType,AlignmentType,BorderStyle,SectionType,TabStopType,Math:M,MathRun,MathSubScript,MathFraction,LineRuleType,VerticalAlign}=d;
const F="Times New Roman", COL=5021, FULL=10282;
const order=[]; const num=k=>{if(!c.refs[k])throw Error('no ref '+k);let i=order.indexOf(k);if(i<0){order.push(k);i=order.length-1}return i+1};
function runs(t,o={}){ // parse markup
  const out=[]; const re=/(\[@(\w+)\])|(\*([^*]+)\*)|(~([^~]+)~)|(\{\{([^}]+)\}\})/g; let i=0,m;
  const push=(x,e={})=>x&&out.push(new TextRun({text:x,font:F,size:20,...o,...e}));
  while(m=re.exec(t)){push(t.slice(i,m.index)); if(m[2])push('['+num(m[2])+']'); else if(m[4])push(m[4],{italics:!o.italics}); else if(m[6])push(m[6],{subScript:true}); else if(m[8])push(m[8],{highlight:'yellow'}); i=re.lastIndex}
  push(t.slice(i)); return out}
const LINE={line:228,lineRule:LineRuleType.AUTO};
const body=(t,ind=true)=>new Paragraph({style:"BodyIEEE",indent:ind?{firstLine:288}:undefined,children:runs(t)});
const ROM=['','I','II','III','IV','V','VI','VII','VIII','IX','X'];
let hn=0,sn=0;
const h1=(t,n=true)=>{sn=0;return new Paragraph({heading:"Heading1",children:[new TextRun({text:n?ROM[++hn]+'.  ':'',font:F,size:20}),new TextRun({text:t,font:F,size:20,smallCaps:true})]})};
const h2=t=>new Paragraph({heading:"Heading2",children:[new TextRun({text:String.fromCharCode(65+sn++)+'.  '+t,font:F,size:20,italics:true})]});
const eq=(t,n)=>new Paragraph({spacing:{before:60,after:120},tabStops:[{type:TabStopType.CENTER,position:COL/2},{type:TabStopType.RIGHT,position:COL}],children:runs('\t'+t+'\t('+n+')')});
const cap=(n,t)=>[new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:160,after:0},children:[new TextRun({text:'TABLE '+ROM[n],font:F,size:16})]}),new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:0,after:80},children:[new TextRun({text:t,font:F,size:16,smallCaps:true})]})];
const L={style:BorderStyle.SINGLE,size:6,color:'000000'},T={style:BorderStyle.SINGLE,size:2,color:'BFBFBF'},N={style:BorderStyle.NONE,size:0,color:'FFFFFF'};
function table(head,rows,w,al=[],rule=true,grp){
  const gr=(g,w)=>{let k=0;return new TableRow({tableHeader:true,cantSplit:true,children:g.map(([t,n])=>{const cw=w.slice(k,k+n).reduce((a,b)=>a+b);k+=n;return new TableCell({columnSpan:n,width:{size:cw,type:WidthType.DXA},margins:{top:22,bottom:22,left:50,right:50},borders:{top:L,bottom:t?T:N,left:N,right:N},children:[new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,children:runs(t||' ',{size:16,bold:true})})]})})})};
  const mk=(cells,hd,last)=>new TableRow({tableHeader:hd,cantSplit:true,children:cells.map((x,i)=>new TableCell({width:{size:w[i],type:WidthType.DXA},verticalAlign:VerticalAlign.CENTER,margins:{top:22,bottom:22,left:50,right:50},borders:{top:hd&&!grp?L:N,bottom:hd||last?L:(rule?T:N),left:N,right:N},children:[new Paragraph({alignment:al[i]||AlignmentType.LEFT,keepNext:!last,children:runs(x||' ',{size:16,bold:hd})})]}))});
  return new Table({width:{size:w.reduce((a,b)=>a+b),type:WidthType.DXA},columnWidths:w,alignment:AlignmentType.CENTER,rows:[...(grp?[gr(grp,w)]:[]),...(head?[mk(head,true,false)]:[]),...rows.map((r,i)=>mk(r,false,i==rows.length-1))]})}
const note=t=>new Paragraph({spacing:{before:50,after:160},children:runs(t,{size:15})});
const secs=[]; let cur=[];
const page={size:{width:11906,height:16838},margin:{top:1080,bottom:1440,left:812,right:812,header:500,footer:500}};
const two={page,type:SectionType.CONTINUOUS,column:{count:2,space:240}}, one={page,type:SectionType.CONTINUOUS};
const flush=p=>{if(cur.length)secs.push({properties:p,children:cur});cur=[]};
// front
const cen=(t,s,e={})=>new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:0},children:runs(t,{size:s,...e})});
cur.push(new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:200},children:[new TextRun({text:'Evaluating Semantic Cache Reliability in',font:F,size:46}),new TextRun({text:'LLM-Powered Applications',font:F,size:46,break:1})]}),
 cen('Kshitij Shinde',22),cen('Dept. of Artificial Intelligence and Data Science',20,{italics:true}),cen('Guru Gobind Singh College of Engineering and Research Centre',20,{italics:true}),cen('Nashik, India',20),cen('{{[your college email]}}   {{[add co-authors and guide here, or delete]}}',20),new Paragraph({spacing:{after:160},children:[]}));
flush({page});
cur.push(new Paragraph({style:"BodyIEEE",indent:{firstLine:288},children:[new TextRun({text:'Abstract',font:F,size:18,bold:true,italics:true}),new TextRun({text:'—'+c.abstract,font:F,size:18,bold:true})]}),
 new Paragraph({style:"BodyIEEE",indent:{firstLine:288},children:[new TextRun({text:'Index Terms—'+c.keywords,font:F,size:18,bold:true,italics:true})]}));
const AL={r:AlignmentType.RIGHT,c:AlignmentType.CENTER};
for(const b of c.body){const k=b[0];
 if(k=='h1')cur.push(h1(b[1])); else if(k=='h1x')cur.push(h1(b[1],false)); else if(k=='h2')cur.push(h2(b[1])); else if(k=='p')cur.push(body(b[1])); else if(k=='p0')cur.push(body(b[1],false)); else if(k=='eq')cur.push(eq(b[1],b[2]));
 else if(k=='li')cur.push(new Paragraph({style:"BodyIEEE",numbering:{reference:'bul',level:0},spacing:{after:30,...LINE},children:runs(b[1])}));
 else if(k=='fig'){const wide=b[4]; if(wide)flush(two); const buf=fs.readFileSync('../figures/'+b[2]+'.png');const W=buf.readUInt32BE(16),H=buf.readUInt32BE(20),w=wide?672:331;cur.push(new Paragraph({alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:100,after:60},children:[new ImageRun({type:'png',data:buf,transformation:{width:w,height:Math.round(w*H/W)},altText:{title:'Fig. '+b[1],description:b[3].replace(/\*/g,''),name:'fig'+b[1]}})]}),new Paragraph({spacing:{after:140},alignment:AlignmentType.JUSTIFIED,children:runs('Fig. '+b[1]+'.  '+b[3],{size:16})})); if(wide)flush(one)}
 else if(k=='table'){const [,n,t,hd,rows,w,al,nt,wide,grp]=b; if(wide)flush(two); cur.push(...cap(n,t),table(hd,rows,w,Array.from(al,x=>AL[x]),true,grp),note(nt)); if(wide)flush(one)}
}
cur.push(h1('References',false));
for(let i=0;i<order.length;i++)cur.push(new Paragraph({alignment:AlignmentType.LEFT,spacing:{after:36},indent:{left:360,hanging:360},tabStops:[{type:TabStopType.LEFT,position:360}],children:runs('['+(i+1)+']\t'+c.refs[order[i]],{size:16})}));
flush(two);
const unused=Object.keys(c.refs).filter(k=>!order.includes(k)); console.log('refs',order.length,'unused',unused);
const doc=new Document({creator:'Kshitij Shinde',title:c.title,styles:{default:{document:{run:{font:F,size:20}},heading1:{run:{font:F,size:20,color:'000000'},paragraph:{alignment:AlignmentType.CENTER,keepNext:true,spacing:{before:200,after:80}}},heading2:{run:{font:F,size:20,italics:true,color:'000000'},paragraph:{keepNext:true,spacing:{before:120,after:60}}}},paragraphStyles:[{id:'BodyIEEE',name:'Body IEEE',basedOn:'Normal',run:{font:F,size:20},paragraph:{alignment:AlignmentType.JUSTIFIED,spacing:{after:80,...LINE}}}]},numbering:{config:[{reference:'bul',levels:[{level:0,format:d.LevelFormat.BULLET,text:'•',alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:360,hanging:200}}}}]}]},sections:secs});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync('Semantic_Cache_Reliability_Paper.docx',b)});
