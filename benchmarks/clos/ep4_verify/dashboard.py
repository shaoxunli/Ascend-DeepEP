"""Self-contained offline report. No network resources or JS dependencies."""

import json

PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepEP · EP4 同机对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#162a40;font:14px/1.6 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1490px;margin:auto;padding:28px 4% 50px}h1{margin:7px 0;font-size:28px;letter-spacing:-.5px}
.top{color:#116656;font-weight:700;letter-spacing:1.3px}.note,small{color:#51677c}
section,.stat,details{border:1px solid #d9e2e8;border-radius:12px;background:white;padding:16px 19px;margin-top:18px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px}.stat b{display:block;font-size:23px}
h2{font-size:18px;margin:0 0 10px}.tools{display:flex;align-items:center;flex-wrap:wrap;gap:9px;margin:12px 0}
input,select,button{font:inherit;border:1px solid #b6c5d1;padding:6px 9px;border-radius:6px;background:white;color:#173456}
input{min-width:220px}select{max-width:100%}button{cursor:pointer}button:disabled{opacity:.4}a{color:#00695a;margin-right:13px}
table{width:100%;border-collapse:collapse;font-size:13px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:9px 10px;border-bottom:1px solid #e8edf1}
th{color:#42576d;background:#f2f6f9;position:sticky;top:0}td:nth-child(-n+3),th:nth-child(-n+3){text-align:left}
tbody tr:hover{background:#f3faf9}td:first-child{font:12px ui-monospace,Consolas,monospace}.wrap{overflow:auto;max-height:65vh}
.bad{color:#af3429}.good{color:#00694c}.faint{color:#76899a}.flag{background:#fff7ed;border-color:#efc493}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;max-height:300px;overflow:auto}
summary{cursor:pointer;font-weight:600}.end{display:flex;gap:9px;justify-content:flex-end;align-items:center;margin-top:12px}
</style>
<main>
<div class="top">DEEPEP　/　GLOBAL CLOS　·　EP4</div>
<h1>主线与 PR #14 同机验证</h1>
<div id="about" class="note"></div>
<div class="stats" id="stats"></div>
<section class="flag" hidden id="alert"><h2 class="bad">数据不完整，请检查异常</h2><pre id="errors"></pre></section>
<section>
<h2>逐配置对照</h2>
<div class="note">A 为主线，B 为 PR。耗时单位为 μs，带宽单位为 GB/s/rank。变化率为 B 相对 A 的配对变化，耗时下降、带宽上升表示改善。</div>
<div class="tools">
<input id="q" type="search" placeholder="筛选配置，如 v2_t4096 或 fp8">
<select id="op"><option value="">所有操作</option></select>
<select id="metric"><option value="key">核心指标</option><option value="">全部指标</option></select>
<select id="state"><option value="">所有判断</option></select>
<button id="clear">重置</button></div>
<div class="wrap"><table><thead><tr><th>配置</th><th>操作</th><th>指标</th><th>主线 A</th><th>PR B</th><th>B − A</th>
<th>变化率</th><th>A/A 波动</th><th>主线漂移</th><th>判断</th></tr></thead><tbody id="body"></tbody></table></div>
<div class="end"><span id="count"></span><button id="prev">上一页</button><button id="next">下一页</button></div>
</section>
<details open><summary>判读口径</summary>
<p>每次调用先在 4 个 Rank 取最慢时间，再统计 P50 和 P95。分配次数、字节按 Rank 和调用取均值。主线和 PR 各显示正式轮次的中位数。各组变化率按 √[(B₁/A₁) × (B₂/A₂)] − 1 计算，再取组间中位数。差值为配对差的中位数。</p>
<p>A/A 波动来自预跑主线及首个正式 A₁，主线漂移取各组 A₂/A₁ 偏离 1 的最大幅度。仅当各组变化都超过两种波动且方向一致时，显示改善或回退提示。这是复测线索，不能替代统计显著性检验。采集完成不代表性能达标。</p>
<p>主线 V1 采用融合 Combine，跨版本对照请看含 Reduce 的 Combine 总和与完整 API。主线 V1 缺少带权 Cached Dispatch。对应不可比项显示单侧数据。逻辑带宽含本卡，远端净载荷带宽排除本卡及路由元数据。两者均按通信 kernel 计时。</p>
<p>分配请求来自 NPU allocator 计数器，创建耗时来自诊断轮中调用线程的 ATen 工厂区间并集。完整 API 墙钟计时包含完成同步。Notify 到通信的空隙还包含等待和主机调度，不能等同于分配耗时。</p></details>
<section><h2>原始记录</h2>
<a href="precision.csv">逐 Rank 精度</a><a href="comparison.csv">对照表</a><a href="runs.csv">逐轮结果</a>
<a href="samples.csv">逐次采样</a><a href="summary.json">汇总 JSON</a><a href="plan.json">运行配置</a></section>
</main><script>
const {summary:s,cfg:c,rows,failures}=__DATA__;
const $=id=>document.getElementById(id);
const node=(tag,text,cls='')=>{const x=document.createElement(tag);x.textContent=text;x.className=cls;return x};
$('about').textContent=[s.model||'待确认',c.suite,'A '+c.revisions.A.slice(0,9),'B '+c.revisions.B.slice(0,9),
 '预热 '+c.warmup,'正式 '+c.samples,'诊断 '+c.diagnostic_samples,'L2 清洗'+(c.flush_l2?'开启':'关闭')].join('　·　');
for(const [name,value,cls] of [['采集状态',s.status,s.status=='COMPLETE'?'good':'bad'],['配置数',s.cases],
['完成轮次',s.runs+' / '+s.expected_runs],['精度通过 · Rank × 配置 × 轮',s.golden_pass+' / '+s.golden_expected],
['性能记录',s.measurements+' / '+s.expected_measurements],['待复测指标行',s.states['回退待复测']||0]]){
const k=node('div',name,'stat');k.append(node('b',value,cls));$('stats').append(k)}
if(s.status!='COMPLETE'){$('alert').hidden=false;$('errors').textContent=s.issues.concat(failures).slice(0,40).join('\n')}
const labels={notify_us:'Notify',layout_us:'Layout',layout_notify_us:'Layout 至 Notify 结束',notify_gap_us:'Notify 到通信间隔',
comm_us:'通信 kernel',reduce_us:'Reduce',permute_us:'Permute',unpermute_us:'Unpermute',combine_total_us:'Combine 总和含 Reduce',
fused_combine_us:'融合 Combine',device_span_us:'设备跨度',caller_us:'调用流事件',submit_us:'主机提交',api_wall_us:'完整 API 墙钟',
tensor_host_us:'Tensor 创建耗时',alloc_requests:'NPU 分配次数',aten_alloc_calls:'ATen 创建次数',alloc_bytes:'分配字节',
requested_bytes:'请求字节',logical_GBps_rank:'逻辑带宽',remote_GBps_rank:'远端净载荷带宽',
output_tensors:'返回的 Tensor 对象数',output_storages:'返回的独立 Storage 数',output_storage_bytes:'返回的 Storage 字节',
live_bytes:'输出存活增量字节',peak_bytes:'峰值增量字节',handle_bytes:'仅留 Handle 增量字节',after_release_bytes:'释放后增量字节',
api_to_notify_us:'提交至 Notify',notify_to_counts_us:'Notify 提交至计数可用',wait_total_us:'等待总数',
wait_experts_us:'等待专家计数',counts_to_outputs_us:'计数可用至输出就绪'};
const label=k=>k.replace(/^(.*?)(_p50|_p95)?$/,(_,t,p)=>(labels[t]||t)+(p?' '+p.slice(1).toUpperCase():''));
const key=new Set(['notify_us_p50','alloc_requests','tensor_host_us_p50','logical_GBps_rank','remote_GBps_rank',
'api_wall_us_p50','api_wall_us_p95','combine_total_us_p50','submit_us_p50','caller_us_p50']);
for(const k of ['op','metric','state']) for(const v of [...new Set(rows.map(x=>x[k]))].sort())
 $(k).add(new Option(k=='metric'?label(v):v,v));
let page=0;const size=80;
const fmt=(x,pct=false)=>x==null?'—':x.toLocaleString('en-US',{maximumFractionDigits:3})+(pct?'%':'');
function show(){
const q=$('q').value.toLowerCase(), op=$('op').value, m=$('metric').value,state=$('state').value;
const f=rows.filter(r=>r.case.toLowerCase().includes(q)&&(!op||r.op==op)&&(!m||(m=='key'?key.has(r.metric):r.metric==m))&&(!state||state==r.state));
$('body').replaceChildren();
for(const r of f.slice(page*size,(page+1)*size)){
 const tr=node('tr','');
 for(const x of [r.case,r.op,label(r.metric),fmt(r.A),fmt(r.B),fmt(r.abs_delta),fmt(r.delta_pct,true),fmt(r.aa_span_pct,true),fmt(r.main_drift_pct,true),r.state]){
 const cls=x=='回退待复测'||x=='数据不完整'?'bad':x=='改善信号'?'good':x=='—'?'faint':'';
 tr.append(node('td',x,cls))}
 $('body').append(tr)}
$('count').textContent=f.length+' 行 · '+(page+1)+' / '+Math.max(1,Math.ceil(f.length/size));
$('prev').disabled=page==0;$('next').disabled=(page+1)*size>=f.length;document.querySelector('.wrap').scrollTop=0}
for(const id of ['q','op','metric','state'])$(id).oninput=()=>{page=0;show()};
$('prev').onclick=()=>{page--;show()};$('next').onclick=()=>{page++;show()};
$('clear').onclick=()=>{$('q').value='';for(const k of ['op','metric','state'])$(k).selectedIndex=0;page=0;show()};
show();</script></html>"""


def render(root, cfg, summary, rows, prec):
    keys = ("suite", "warmup", "samples", "diagnostic_samples", "flush_l2", "revisions")
    failures = [
        f"{p['run']}/{p['case']}/rank{p['rank']} {p['stage']} {p['error']}"
        for p in prec
        if p["status"] != "PASS"
    ]
    data = dict(summary=summary, cfg={k: cfg[k] for k in keys}, rows=rows, failures=failures[:40])
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    (root / "report.html").write_text(PAGE.replace("__DATA__", encoded), encoding="utf-8")
