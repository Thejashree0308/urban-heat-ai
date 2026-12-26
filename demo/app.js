const el=id=>document.getElementById(id)
const fields={lst_mean:'Observed LST (°C)',pred_mean:'Predicted LST (°C)',bias_c:'Bias (°C)',rmse_c:'RMSE (°C)',albedo_mean:'Mean albedo',ndvi_mean:'NDVI',ndbi_mean:'NDBI',mndwi_mean:'MNDWI',dem_mean:'Elevation (m)'}
const fmt=(v,k)=>v.toFixed(k.endsWith('i_mean')||k==='albedo_mean'?3:2)
async function start(){
 const {cities,models,land,shap}=await (await fetch('/results.json')).json()
 const map=el('map'),tip=el('tip'),a=el('first'),b=el('second'),m=el('metric')
 el('land').setAttribute('d',land)
 for(const key in fields)m.add(new Option(fields[key],key))
 for(const select of [a,b])cities.forEach((c,i)=>select.add(new Option(c.City,i)))
 b.selectedIndex=cities.findIndex(c=>c.City==='Berlin')
 const dots=cities.map((c,i)=>{
  const dot=document.createElementNS(map.namespaceURI,'circle')
  dot.setAttribute('cx',180+c.longitude)
  dot.setAttribute('cy',90-c.latitude)
  dot.onclick=()=>{a.selectedIndex=i;render()}
  dot.onpointermove=e=>{
   tip.textContent=c.City+' · '+fields[m.value]+' '+fmt(c[m.value],m.value)
   tip.hidden=false
   tip.style.left=Math.max(0,Math.min(innerWidth-tip.offsetWidth-8,e.clientX+12))+'px'
   tip.style.top=Math.max(0,e.clientY-48)+'px'
  }
  dot.onpointerleave=()=>tip.hidden=true
  map.append(dot)
  return dot
 })
 let zoom=1,x=0,y=0,drag
 function view(){
  const w=360/zoom,h=180/zoom
  x=Math.min(360-w,Math.max(0,x));y=Math.min(180-h,Math.max(0,y))
  map.setAttribute('viewBox',[x,y,w,h].join(' '))
  dots.forEach(dot=>{dot.setAttribute('r',3/zoom);dot.style.strokeWidth=(dot.classList.contains('selected')?1.3:.5)/zoom})
 }
 function scale(f){
  const prev=zoom
  zoom=Math.max(1,Math.min(12,zoom*f))
  x+=180/prev-180/zoom;y+=90/prev-90/zoom;view()
 }
 el('plus').onclick=()=>scale(1.6)
 el('minus').onclick=()=>scale(1/1.6)
 el('reset').onclick=()=>scale(0)
 map.onpointerdown=e=>{
  if(e.target.tagName==='circle')return
  drag=[e.clientX,e.clientY,x,y];map.setPointerCapture(e.pointerId)
 }
 map.onpointermove=e=>{
  if(!drag)return
  const ratio=360/zoom/map.getBoundingClientRect().width
  x=drag[2]+(drag[0]-e.clientX)*ratio;y=drag[3]+(drag[1]-e.clientY)*ratio;view()
 }
 map.onlostpointercapture=map.onpointercancel=map.onpointerup=()=>drag=null
 function render(){
  const k=m.value,values=cities.map(c=>c[k])
  let lo=Math.min(...values),hi=Math.max(...values)
  if(k==='bias_c'){hi=Math.max(-lo,hi);lo=-hi}
  el('low').textContent=fmt(lo,k);el('high').textContent=fmt(hi,k)
  const colors=['#194976','#4788ad','#86b7bf','#ead58d','#ec9a49','#da532e','#8f1939']
  el('ramp').style.background='linear-gradient(to right,'+colors.join(',')+')'
  dots.forEach((dot,i)=>{
   dot.setAttribute('fill',colors[Math.round(6*(values[i]-lo)/(hi-lo))])
   dot.classList.toggle('selected',i===+a.value||i===+b.value)
  })
  view()
  el('compare').replaceChildren()
  for(const sel of [a,b]){
   const c=cities[sel.value],item=document.createElement('article')
   item.textContent=c.City+' · '+c.n.toLocaleString('en-US')+' rows'
   const num=document.createElement('strong')
   num.textContent=fmt(c[k],k)
   item.append(num,fields[k]);el('compare').append(item)
  }
 }
 a.onchange=b.onchange=m.onchange=render;render()
 const names={dummy:'Mean baseline',random_forest:'Random Forest',xgboost:'XGBoost',linear:'Linear regression'}
 for(const row of models){
  const tr=el('models').insertRow()
  for(const v of [names[row.model],row.rmse.toFixed(2),row.rmse_mean.toFixed(2)+' ± '+row.rmse_std.toFixed(2)])tr.insertCell().textContent=v
 }
 for(const row of shap){
  const bar=document.createElement('div'),mark=document.createElement('i')
  bar.className='bar';mark.style.width=100*row.mean_abs_shap/shap[0].mean_abs_shap+'%'
  bar.append(row.feature.replace('_',' '),mark,row.mean_abs_shap.toFixed(2))
  el('features').append(bar)
 }
}
start().catch(()=>document.querySelector('main').textContent='Unable to load the saved results. Please reload this page.')
