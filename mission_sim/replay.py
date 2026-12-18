"""Dependency-free, offline replay for mission experiment records.

The viewer is an evaluator view of recorded global state. It does not control
robots, change a record, or supply any observation to a planner.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_replay(record: dict[str, Any], path: str | Path) -> Path:
    """Write one self-contained HTML file; no server or internet is required."""
    if record.get("schema_version") != 1:
        raise ValueError("Replay requires schema_version=1")
    if not isinstance(record.get("frames"), list) or not record["frames"]:
        raise ValueError("Replay requires at least one frame")
    # Embedded JSON must not be able to terminate its script element.
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False)
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    template = _HTML
    if str(record.get("metrics", {}).get("fidelity", "")).startswith("isaac_"):
        template = template.replace("理想定位 · 抽象技能 · 任务级验证", "Isaac 实际状态 · ONNX 关节控制 · 抽象锁扣")
        template = template.replace("图中长度按节点坐标显示，技能耗时按场景边长计算。", "轨迹来自 Isaac 实测位姿；导航完成由实际到达和停稳反馈判定。")
        template = template.replace("本回放不验证轮足动力学、机械对接接触、真实感知精度或 sim-to-real；COMBINED 通行能力是场景配置。控制器标签为 rule 时属于离线基线，不代表已调用大模型。", "这是 Isaac 实时运行记录的二维回放。活动机器人采用关节动力学与 ONNX 策略；锁扣使用有条件模型切换。COMBINED 通行能力属于场景规则，不等于已证明越障极限。rule 表示规则决策，未调用大模型。")
    destination.write_text(template.replace("__MISSION_RECORD__", payload), encoding="utf-8")
    return destination


_HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>D1 多智能体任务仿真回放</title>
<style>
:root{color-scheme:dark;--bg:#0c1422;--panel:#152237;--line:#2b3e58;--text:#e4edf8;--muted:#a5b7cf;--a:#60a5fa;--b:#ffb454;--ab:#c4a0ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1520px;margin:auto;padding:24px}h1{font-size:25px;letter-spacing:.025em;margin:0 0 5px}p{margin:5px 0;color:var(--muted)}
header{margin-bottom:20px}.pill{display:inline-block;padding:3px 10px;border:1px solid var(--line);border-radius:20px;margin:5px 7px 0 0;font-size:13px}
.layout{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(310px,1fr);gap:16px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:17px;min-width:0}
.map{padding:0;overflow:hidden}svg{width:100%;display:block;aspect-ratio:1.4;background:#101c2d}.legend{padding:9px 17px;font-size:13px;color:var(--muted);display:flex;flex-wrap:wrap;gap:6px 16px}.legend span::before{content:"";display:inline-block;width:14px;height:4px;background:var(--c);vertical-align:middle;margin-right:6px}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:15px 0}.controls input{flex:1;min-width:150px;accent-color:#60a5fa}.controls output{font-variant-numeric:tabular-nums;min-width:108px}
button,select{background:#213653;color:var(--text);border:1px solid #416084;border-radius:7px;padding:8px 11px;font:inherit;cursor:pointer}button:hover,select:hover{background:#2d4669}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid #b4d6ff;outline-offset:3px}
h2{font-size:16px;margin:0 0 10px}.side{display:grid;gap:16px;align-content:start}.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.fact{background:#101c2d;border-radius:8px;padding:10px}.fact b{display:block;font-size:21px}.fact small{color:var(--muted)}
.tasks{display:grid;gap:7px}.task{display:flex;justify-content:space-between;gap:10px;border-bottom:1px solid var(--line);padding:7px 0}.task small{display:block;color:var(--muted)}.done{color:#86efac}.pending{color:#d5deeb}.active{color:#facc15}
.events{max-height:300px;overflow:auto;scrollbar-color:#38506e transparent}.event{border-left:2px solid #426185;padding:5px 9px;margin:7px 0;overflow-wrap:anywhere}.event time{color:#a5b7cf;font-size:12px}.event div{white-space:pre-wrap;font-size:13px}.empty{color:var(--muted);font-size:13px}
.foot{font-size:12px;margin-top:16px}.job{font-size:13px;margin:5px 0;overflow-wrap:anywhere}.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}.metric{font-size:12px;color:var(--muted);overflow-wrap:anywhere}.metric b{display:block;color:var(--text);font-size:14px}.caption{padding:10px 17px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}
@media(max-width:900px){main{padding:12px}.layout{grid-template-columns:1fr}.facts{grid-template-columns:repeat(3,1fr)}.events{max-height:280px}.metrics{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main>
<header><h1>D1 多智能体任务仿真</h1><p id="scenario"></p><span class="pill" id="controller"></span><span class="pill">理想定位 · 抽象技能 · 任务级验证</span><span class="pill">离线实验回放</span></header>
<div class="controls"><button id="play" type="button">播放</button><button id="reset" type="button">回到开始</button><input aria-label="回放进度" id="seek" type="range" min="0" value="0" step="1"><output id="clock"></output><label>速度 <select id="speed"><option value="1">1×</option><option value="4" selected>4×</option><option value="10">10×</option><option value="30">30×</option></select></label></div>
<div class="layout"><section>
<div class="panel map"><svg id="map" viewBox="0 0 1000 710" role="img" aria-label="任务地图和机器人轨迹"></svg>
<div class="legend"><span style="--c:#60a5fa">A / D1h</span><span style="--c:#ffb454">B / D1h</span><span style="--c:#c4a0ff">AB / D1</span><span style="--c:#bd8bff">合体可通行边</span><span style="--c:#2dd4bf">分体可通行边</span><span style="--c:#f87171">阻断边</span></div>
<div class="caption">圆环：可合体点；方框：可分体点；黄色菱形：未完成任务。图中长度按节点坐标显示，技能耗时按场景边长计算。同一节点含独立停靠位；重合图标仅作显示错位，不改变定位和轨迹。全局回放仅供评估，Agent 的输入由观测接口决定。</div></div>
<div class="panel"><h2>整次实验指标</h2><div id="metrics" class="metrics"></div></div>
</section><aside class="side"><div class="panel"><div class="facts"><div class="fact"><b id="mode"></b><small>当前构型</small></div><div class="fact"><b id="completed"></b><small>任务完成</small></div><div class="fact"><b id="epoch"></b><small>构型版本</small></div></div><div id="jobs"></div></div>
<div class="panel"><h2>任务状态</h2><div id="tasks" class="tasks"></div></div>
<div class="panel"><h2>决策与技能事件</h2><div id="events" class="events" aria-live="off"></div></div></aside></div>
<p class="foot">本回放不验证轮足动力学、机械对接接触、真实感知精度或 sim-to-real；COMBINED 通行能力是场景配置。控制器标签为 rule 时属于离线基线，不代表已调用大模型。</p>
</main><script id="record" type="application/json">__MISSION_RECORD__</script><script>
"use strict";
const data=JSON.parse(document.getElementById('record').textContent), frames=data.frames;
const $=id=>document.getElementById(id), NS='http://www.w3.org/2000/svg';
const colors={A:'#60a5fa',B:'#ffb454',AB:'#c4a0ff'}, modes={SPLIT:'分体',DOCKING:'合体中',COMBINED:'合体',SPLITTING:'分体中'};
const stateLabels={pending:'待执行',running:'执行中',active:'执行中',completed:'已完成',done:'已完成',failed:'失败',cancelled:'取消'};
let index=0,playing=false,playTime=Number(frames[0].time||0),lastTick=null,lastEventKey='';
const finishTime=Number(frames[frames.length-1].time||0);
$('scenario').textContent=data.scenario?.name||'任务场景';$('controller').textContent='控制器：'+(data.controller||'unknown');$('seek').max=frames.length-1;
function svg(name,attrs={},text){const e=document.createElementNS(NS,name);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));if(text!==undefined)e.textContent=String(text);$('map').appendChild(e);return e;}
function item(parent,tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=String(text);parent.appendChild(e);return e;}
const metricLabels={success:'任务成功',completion_time:'完成时间',makespan:'总耗时',sim_time:'仿真时间',completed_tasks:'完成任务',total_tasks:'任务数',merge_count:'合体次数',split_count:'分体次数',failed_skills:'技能失败',distance:'总里程',llm_calls:'模型调用',input_tokens:'输入 token',output_tokens:'输出 token',inference_seconds:'推理墙钟秒',weighted_completion:'加权完成时间'};
for(const [key,val] of Object.entries(data.metrics||{})){const d=item($('metrics'),'div','metric',metricLabels[key]||key);item(d,'b','',typeof val==='number'?Number(val.toFixed(3)):typeof val==='object'?JSON.stringify(val):val);}
function draw(frame){
 const graph=frame.graph||data.scenario.graph, nodes=graph.nodes||{}, entries=Object.entries(nodes);$('map').replaceChildren();if(!entries.length)return;
 const xs=entries.map(([,v])=>v.xy[0]),ys=entries.map(([,v])=>v.xy[1]);const xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);
 const scale=Math.min(820/Math.max(1,xmax-xmin),530/Math.max(1,ymax-ymin));const xy=p=>[500+(p[0]-(xmin+xmax)/2)*scale,355-(p[1]-(ymin+ymax)/2)*scale];
 for(let x=40;x<1000;x+=40)svg('line',{x1:x,y1:0,x2:x,y2:710,stroke:'#203047','stroke-width':.6});for(let y=30;y<710;y+=40)svg('line',{x1:0,y1:y,x2:1000,y2:y,stroke:'#203047','stroke-width':.6});
 for(const edge of graph.edges||[]){if(!nodes[edge.a]||!nodes[edge.b])continue;const a=xy(nodes[edge.a].xy),b=xy(nodes[edge.b].xy);const color=edge.blocked?'#f87171':edge.requires==='COMBINED'?'#bd8bff':edge.requires==='SPLIT'?'#2dd4bf':'#6a7e99';svg('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:color,'stroke-width':edge.requires==='COMBINED'?8:5,'stroke-dasharray':edge.blocked?'10 9':'none','stroke-linecap':'round'});const length=typeof edge.length==='number'?String(Number(edge.length.toFixed(2)))+' m':'';svg('text',{x:(a[0]+b[0])/2+8,y:(a[1]+b[1])/2-8,fill:'#b4c5dd','font-size':13,stroke:'#101c2d','stroke-width':4,'paint-order':'stroke'},length+(edge.blocked?' ×':''));}
 for(const [id,node] of entries){const [x,y]=xy(node.xy);if(node.dock)svg('circle',{cx:x,cy:y,r:22,fill:'none',stroke:'#778fac','stroke-width':2});if(node.split)svg('rect',{x:x-26,y:y-26,width:52,height:52,rx:8,fill:'none',stroke:'#4d6481','stroke-width':1});svg('circle',{cx:x,cy:y,r:7,fill:'#a6b8d0',stroke:'#101c2d','stroke-width':2});svg('text',{x,y:y+43,'text-anchor':'middle',fill:'#d3e0f1','font-size':15,stroke:'#101c2d','stroke-width':4,'paint-order':'stroke'},node.label||id);}
 const taskCount={};for(const task of frame.tasks||[]){if(!nodes[task.node])continue;const [x,y]=xy(nodes[task.node].xy),offset=taskCount[task.node]||0;taskCount[task.node]=offset+1;const done=['completed','done'].includes(task.status),tx=x+29+offset*18,ty=y-26;svg('path',{d:`M ${tx} ${ty-7} l 7 7 -7 7 -7 -7 Z`,fill:done?'#86efac':'#facc15',stroke:'#101c2d','stroke-width':2});}
 // Short trails preserve the story at a glance without hiding the map.
 for(const name of ['A','B','AB']){let points=[];for(let i=Math.max(0,index-55);i<=index;i++){const r=frames[i].robots?.[name];if(!r||r.active===false){points=[];continue;}if(r.pose)points.push(xy(r.pose).join(','));}if(points.length>1)svg('polyline',{points:points.join(' '),fill:'none',stroke:colors[name],'stroke-width':3,opacity:.5});}
 const halves=[frame.robots?.A,frame.robots?.B];const sharedBay=halves.every(r=>r&&r.active!==false&&r.pose)&&Math.hypot(halves[0].pose[0]-halves[1].pose[0],halves[0].pose[1]-halves[1].pose[1])<1e-5;
 for(const [name,robot] of Object.entries(frame.robots||{})){if(robot.active===false||!robot.pose)continue;const [actualX,y]=xy(robot.pose),offset=sharedBay?(name==='A'?-18:name==='B'?18:0):0,x=actualX+offset,color=colors[name]||'#fff',angle=-Number(robot.pose[2]||0)*180/Math.PI;if(offset)svg('line',{x1:actualX,y1:y,x2:x,y2:y,stroke:color,'stroke-width':1,'stroke-dasharray':'3 3',opacity:.6});svg('circle',{cx:x,cy:y,r:name==='AB'?29:23,fill:color,opacity:.14});svg('rect',{'data-robot':name,'data-visual-offset':offset,x:x-(name==='AB'?22:15),y:y-12,width:name==='AB'?44:30,height:24,rx:7,fill:color,stroke:'#fff','stroke-width':1.5,transform:`rotate(${angle} ${x} ${y})`});svg('path',{d:`M ${x+11} ${y-5} l 8 5 -8 5`,fill:'none',stroke:'#102136','stroke-width':2,transform:`rotate(${angle} ${x} ${y})`});svg('text',{x,y:y-32,'text-anchor':'middle',fill:color,'font-size':17,'font-weight':700,stroke:'#101c2d','stroke-width':4,'paint-order':'stroke'},name);}
}
function show(){
 const frame=frames[index],t=Number(frame.time||0);$('seek').value=index;$('clock').textContent=t.toFixed(1)+' / '+finishTime.toFixed(1)+' s';$('mode').textContent=modes[frame.mode]||frame.mode;$('epoch').textContent=frame.epoch??0;
 const tasks=frame.tasks||[];$('completed').textContent=tasks.filter(x=>['completed','done'].includes(x.status)).length+'/'+tasks.length;$('tasks').replaceChildren();
 for(const task of tasks){const row=item($('tasks'),'div','task');const left=item(row,'div','',task.id);item(left,'small','',task.node+' · '+(task.requires||'ANY')+' · 优先级 '+(task.priority??1));item(row,'span',['completed','done'].includes(task.status)?'done':['running','active'].includes(task.status)?'active':'pending',stateLabels[task.status]||task.status);}
 $('jobs').replaceChildren();for(const job of frame.active_jobs||[])item($('jobs'),'div','job',typeof job==='string'?job:JSON.stringify(job));if(!(frame.active_jobs||[]).length)item($('jobs'),'div','empty','当前无运行技能');
 const events=(data.events||[]).filter(e=>Number(e.time||0)<=t+1e-8);const eventKey=index+':'+events.length;
 if(eventKey!==lastEventKey){lastEventKey=eventKey;$('events').replaceChildren();for(const e of events.slice(-40).reverse()){const box=item($('events'),'div','event');item(box,'time','',Number(e.time||0).toFixed(1)+' s · '+(e.type||'event'));const rest={...e};delete rest.time;delete rest.type;item(box,'div','',JSON.stringify(rest,null,2));}if(!events.length)item($('events'),'div','empty','尚无事件');}
 draw(frame);
}
function setPlaying(value){playing=value;lastTick=null;$('play').textContent=playing?'暂停':'播放';}
$('play').onclick=()=>{if(!playing&&index===frames.length-1){index=0;playTime=Number(frames[0].time||0);show();}setPlaying(!playing);};$('reset').onclick=()=>{setPlaying(false);index=0;playTime=Number(frames[0].time||0);show();};$('seek').oninput=()=>{index=Number($('seek').value);playTime=Number(frames[index].time||0);lastTick=null;show();};
function tick(now){if(playing){if(lastTick!==null)playTime+=Math.min((now-lastTick)/1000,.25)*Number($('speed').value);lastTick=now;const old=index;while(index+1<frames.length&&Number(frames[index+1].time||0)<=playTime)index++;if(old!==index)show();if(index===frames.length-1)setPlaying(false);}requestAnimationFrame(tick);}show();requestAnimationFrame(tick);
</script></body></html>'''
