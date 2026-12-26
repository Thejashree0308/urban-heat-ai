import {createServer} from 'node:http'
import {readFileSync} from 'node:fs'
const routes=new Map([['/healthz',['text/plain','ok']]])
for (const [path,file,type] of [['/','index.html','text/html'],['/app.js','app.js','text/javascript'],['/results.json','results.json','application/json']]){
 routes.set(path,[type,readFileSync(new URL(file,import.meta.url))])
}
createServer((req,res)=>{
 const route=routes.get(req.url.split('?')[0])
 if(!route){res.writeHead(404);res.end();return}
 res.writeHead(200,{'Content-Type':route[0]+'; charset=utf-8','X-Content-Type-Options':'nosniff','Content-Security-Policy':"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"})
 res.end(route[1])
}).listen(Number(process.env.PORT||10000),process.env.HOST||'0.0.0.0')
