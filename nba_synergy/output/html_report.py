"""Self-contained HTML report. Data is embedded as JSON and drawn as SVG."""
import json

from models.skills import OFF_SKILLS

TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Two-player synergy</title><style>
:root{color-scheme:light;--bg:#fff;--ink:#191919;--mute:#666;--line:#e2e2e2;--s1:#257de0;--neg:236,70,71;--pos:37,125,224;--mid:#efefef}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--mute:#9c9c9c;--line:#383838;--s1:#338ced;--neg:235,98,99;--pos:51,140,237;--mid:#383838}}
body{background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif;margin:0}
main{max-width:880px;margin:0 auto;padding:40px 16px 80px}h1{font-size:28px;line-height:1.25;margin:0 0 12px}
h2{font-size:20px;margin:44px 0 6px}p{margin:6px 0 14px;max-width:70ch}.m{color:var(--mute);font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;width:100%}
th,td{padding:6px 8px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--mute);font-weight:500}
.n{text-align:right;font-variant-numeric:tabular-nums}
#grid td{text-align:center;border:2px solid var(--bg);min-width:62px;height:40px;font-variant-numeric:tabular-nums}
#grid td:focus,#grid td:hover{outline:2px solid var(--ink)}#grid th{border:0;font-size:13px}
input,select{font:inherit;font-size:14px;padding:6px 8px;background:var(--bg);color:var(--ink);border:1px solid var(--mute);border-radius:6px;margin:0 8px 10px 0}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;padding:6px 9px;border-radius:6px;display:none;max-width:260px}
svg text{fill:var(--mute);font-size:13px}</style></head><body><main>
<h1>Skill overlap between two on-ball players costs offense. Little else about pairings is large enough to measure.</h1>
<p id="lede"></p>
<h2>Which skills fit together on offense</h2>
<p class="m">Points per 100 possessions gained or lost when one player has skill A and a teammate has skill B, both at full strength, beyond their individual impact. Estimates are pulled toward zero; faded text means the 90% range includes zero.</p>
<div class="scroll"><table id="grid"></table></div>
<h2>The on-ball overlap penalty shows up every season</h2>
<p class="m">Effect if two teammates both maxed out all four on-ball skills (pull-up, midrange/post, driving, playmaking). Most duos are near zero; the most ball-dominant real pairs, such as Dončić with Irving, reach about 70 to 90% of it. Bars are 95% intervals; each season is estimated separately.</p>
<div id="dots"></div>
<h2>Grouped into three families</h2><div class="scroll"><table id="fam"></table></div>
<h2>Duos</h2>
<p class="m">Offensive fit in points per 100 possessions relative to the average teammate duo that season. This is <b>fit, not quality</b>: a great pair can overlap and still be great. "From skills" is the pattern above; "their own" is what that duo showed beyond it, heavily shrunk because single-duo results are mostly noise.</p>
<div><select id="season" aria-label="Season"></select><input id="q" placeholder="Player or team" aria-label="Player or team"><select id="ord" aria-label="Order"><option value="1">Best fit first</option><option value="-1">Worst fit first</option></select></div>
<div class="scroll"><table id="duos"></table></div><p class="m" id="cnt"></p>
<h2>How we know, and what we don't</h2><div class="scroll"><table id="val"></table></div>
</main><div id="tip" role="status"></div><script>
const D=__DATA__,$=i=>document.getElementById(i),f=(x,d=1)=>(x>0?'+':x<0?'\u2212':'')+Math.abs(x).toFixed(d);
function el(t,x,c){const e=document.createElement(t);if(x!=null)e.textContent=x;if(c)e.className=c;return e}
function row(p,cells,tag='td'){const r=el('tr');cells.forEach(c=>{const num=typeof c==='string'&&/^[+\u2212]?[\d.,]+%?( ± .*)?$/.test(c);r.append(el(tag,c,num?'n':''))});p.append(r);return r}
const v=D.v;
$('lede').textContent=`From ${v.possessions.toLocaleString()} possessions over ${v.games.toLocaleString()} games (2020-21 to 2025-26), rating every player on ten skills at once and controlling for all ten players on the floor, home court and score.`;
const tip=$('tip');function hover(e,t){e.tabIndex=0;const s=ev=>{tip.textContent=t;tip.style.display='block';const r=e.getBoundingClientRect();tip.style.left=Math.max(8,Math.min(innerWidth-270,r.left))+'px';tip.style.top=(r.bottom+6)+'px'};e.onpointerenter=e.onfocus=s;e.onpointerleave=e.onblur=()=>tip.style.display='none'}
const g=$('grid'),K=D.skills;{const h=el('tr');h.append(el('th'));K.forEach(k=>h.append(el('th',k)));g.append(h)}
K.forEach((a,i)=>{const r=el('tr');r.append(el('th',a));K.forEach((b,j)=>{if(j>i){r.append(el('td'));return}
 const c=D.grid.find(z=>(z.skill_a==a&&z.skill_b==b)||(z.skill_a==b&&z.skill_b==a)),t=el('td',f(c.effect));
 const s=Math.min(1,Math.abs(c.effect)/.7)*.6;t.style.background=`linear-gradient(rgba(var(--${c.effect<0?'neg':'pos'}),${s}),rgba(var(--${c.effect<0?'neg':'pos'}),${s})),var(--mid)`;
 if(Math.abs(c.effect)<1.645*c.sd)t.style.color='var(--mute)';else t.style.fontWeight=700;
 hover(t,`${f(c.effect,2)} ± ${(1.645*c.sd).toFixed(2)} (90%): ${a} with ${b}`);r.append(t)});g.append(r)});
{const W=640,H=230,lo=-12,hi=2,x=q=>90+(q-lo)/(hi-lo)*(W-110),ns='http://www.w3.org/2000/svg',s=document.createElementNS(ns,'svg');s.setAttribute('viewBox',`0 0 ${W} ${H}`);s.style.width='100%';s.style.maxWidth=W+'px';
const a=(t,o,x)=>{const e=document.createElementNS(ns,t);for(const k in o)e.setAttribute(k,o[k]);if(x)e.textContent=x;s.append(e);return e};
for(let q=lo;q<=hi;q+=2){a('line',{x1:x(q),x2:x(q),y1:8,y2:200,stroke:q?'var(--line)':'var(--mute)'});a('text',{x:x(q),y:220,'text-anchor':'middle'},f(q,0))}
D.season.forEach((d,i)=>{const y=24+i*31;a('text',{x:0,y:y+5},d.season);a('line',{x1:x(d.effect-1.96*d.se),x2:x(d.effect+1.96*d.se),y1:y,y2:y,stroke:'var(--s1)','stroke-width':2});a('circle',{cx:x(d.effect),cy:y,r:5,fill:'var(--s1)'});hover(a('rect',{x:90,y:y-15,width:W-110,height:30,fill:'transparent'}),`${f(d.effect)} ± ${(1.96*d.se).toFixed(1)} in ${d.season}`)});$('dots').append(s)}
row($('fam'),['Player A','Player B','Effect ± 95%'],'th');D.fam.forEach(d=>row($('fam'),[d.family_a,d.family_b,`${f(d.effect)} ± ${(1.96*d.se).toFixed(1)}`]));
const ss=[...new Set(D.duos.map(d=>d.season))].sort().reverse();ss.forEach(s=>$('season').append(el('option',s)));
const norm=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase();
function draw(){const t=$('duos');t.replaceChildren();row(t,['Duo','Team','Shared poss.','From skills','Their own','Total fit'],'th');const q=norm($('q').value);
const r=D.duos.filter(d=>d.season==$('season').value&&norm(d.player_a+' '+d.player_b+' '+d.team).includes(q)).sort((a,b)=>$('ord').value*(b.total_fit-a.total_fit));
r.slice(0,20).forEach(d=>row(t,[d.player_a+' + '+d.player_b,d.team,d.shared_off_poss.toLocaleString(),f(d.skill_fit),f(d.own_residual),f(d.total_fit)]));$('cnt').textContent=`Showing ${Math.min(20,r.length)} of ${r.length} duos with 500+ shared offensive possessions.`}
['season','q','ord'].forEach(i=>$(i).oninput=draw);draw();
row($('val'),['Check','Result'],'th');[
['Predicts a season it was not trained on (1 = fully, 0 = not at all)',`${v.held_slope.toFixed(2)} ± ${(1.96*v.held_se).toFixed(2)}`],
[`Fit improvement, real skills vs ${v.n_perm} random reshuffles`,`${v.gain.toFixed(0)} real; reshuffles average ${v.perm_mean.toFixed(0)}, highest ${v.perm_max.toFixed(0)}`],
['On-ball overlap when skills come only from the player\u2019s other seasons',`${f(v.other_effect)} ± ${(1.96*v.other_se).toFixed(1)}`],
['Evidence: several skills per player vs one archetype label (log-likelihood)',`${v.ll_off.toFixed(1)} vs ${v.ll_onelabel.toFixed(1)}`],
['Evidence for defensive skill pairings',`${v.ll_def.toFixed(1)}: none detected with blocks, steals and rebounds`],
['Does a duo\u2019s own leftover repeat between odd and even games?',`Barely: correlation ${v.duo_r.toFixed(2)} at 800+ possessions per half`],
].forEach(r=>row($('val'),r));
</script></body></html>"""


def write_report(path, grid, fam, by_season, duos, players, v):
    data = {
        "skills": list(OFF_SKILLS), "v": v,
        "grid": grid[grid.side == "off"].round(3).to_dict("records"),
        "fam": fam.round(3).to_dict("records"), "season": by_season.round(3).to_dict("records"),
        "duos": duos.drop(columns=["player_a_id", "player_b_id"]).round(2).to_dict("records"),
    }
    js = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    path.write_text(TEMPLATE.replace("__DATA__", js), encoding="utf-8")
