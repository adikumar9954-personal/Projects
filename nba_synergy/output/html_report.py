"""Self-contained HTML report. Data is embedded as JSON and drawn as SVG."""
import json

import pandas as pd

from models.player_skills import OFFENSIVE_SKILLS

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
#skill-pairs td{text-align:center;border:2px solid var(--bg);min-width:62px;height:40px;font-variant-numeric:tabular-nums}
#skill-pairs td:focus,#skill-pairs td:hover{outline:2px solid var(--ink)}#skill-pairs th{border:0;font-size:13px}
input,select{font:inherit;font-size:14px;padding:6px 8px;background:var(--bg);color:var(--ink);border:1px solid var(--mute);border-radius:6px;margin:0 8px 10px 0}
#tooltip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;padding:6px 9px;border-radius:6px;display:none;max-width:260px}
svg text{fill:var(--mute);font-size:13px}</style></head><body><main>
<h1>Skill overlap between two on-ball players costs offense. Little else about pairings is large enough to measure.</h1>
<p id="summary"></p>
<h2>Which skills fit together on offense</h2>
<p class="m">Points per 100 possessions gained or lost when one player has skill A and a teammate has skill B, both at full strength, beyond their individual impact. Estimates are pulled toward zero; faded text means the 90% range includes zero.</p>
<div class="scroll"><table id="skill-pairs"></table></div>
<h2>The on-ball overlap penalty shows up in all six full seasons</h2>
<p class="m">Effect if two teammates both maxed out all four on-ball skills (pull-up, midrange/post, driving, playmaking). Most duos are near zero; the most ball-dominant real pairs, such as Dončić with Irving, reach about 70 to 90% of it. Bars are 95% intervals; each season is estimated separately. <span id="current-season"></span></p>
<div id="overlap-by-season"></div>
<h2>Grouped into three skill types</h2><div class="scroll"><table id="skill-group-pairs"></table></div>
<h2>Duos with the most predicted on-ball overlap</h2>
<p class="m">Predicted points lost per 100 possessions because both players are on-ball creators, from their skill scores; it is not how the duo actually performed. A great pair can overlap and still be great. "Season total" multiplies it by how much they have played together. 2026-27 uses skills from earlier seasons, so duos with a rookie are missing.</p>
<div><select id="season" aria-label="Season"></select><input id="search" placeholder="Player or team" aria-label="Player or team"><select id="sort-order" aria-label="Order"><option value="predicted_overlap">Most overlap per 100</option><option value="predicted_season_points">Largest season total</option></select></div>
<div class="scroll"><table id="duo-table"></table></div><p class="m" id="duo-count"></p>
<h2>How we know, and what we don't</h2><div class="scroll"><table id="checks"></table></div>
</main><div id="tooltip" role="status"></div><script>
const report=__DATA__,byId=id=>document.getElementById(id),signed=(x,d=1)=>(x>0?'+':x<0?'\u2212':'')+Math.abs(x).toFixed(d);
function el(t,x,c){const e=document.createElement(t);if(x!=null)e.textContent=x;if(c)e.className=c;return e}
function row(p,cells,tag='td'){const r=el('tr');cells.forEach(c=>{const num=typeof c==='string'&&/^[+\u2212]?[\d.,]+%?( ± .*)?$/.test(c);r.append(el(tag,c,num?'n':''))});p.append(r);return r}
const checks=report.checks;
byId('summary').textContent=`From ${checks.possessions.toLocaleString()} possessions over ${checks.games.toLocaleString()} games (2020-21 to 2025-26), rating every player on ten skills at once and controlling for all ten players on the floor, home court and score.`;
const tip=byId('tooltip');function hover(e,t){e.tabIndex=0;const s=ev=>{tip.textContent=t;tip.style.display='block';const r=e.getBoundingClientRect();tip.style.left=Math.max(8,Math.min(innerWidth-270,r.left))+'px';tip.style.top=(r.bottom+6)+'px'};e.onpointerenter=e.onfocus=s;e.onpointerleave=e.onblur=()=>tip.style.display='none'}
const g=byId('skill-pairs'),K=report.skills;{const h=el('tr');h.append(el('th'));K.forEach(k=>h.append(el('th',k)));g.append(h)}
K.forEach((a,i)=>{const r=el('tr');r.append(el('th',a));K.forEach((b,j)=>{if(j>i){r.append(el('td'));return}
 const c=report.skillPairs.find(z=>(z.skill_a==a&&z.skill_b==b)||(z.skill_a==b&&z.skill_b==a)),t=el('td',signed(c.effect));
 const s=Math.min(1,Math.abs(c.effect)/.7)*.6;t.style.background=`linear-gradient(rgba(var(--${c.effect<0?'neg':'pos'}),${s}),rgba(var(--${c.effect<0?'neg':'pos'}),${s})),var(--mid)`;
 if(Math.abs(c.effect)<1.645*c.uncertainty)t.style.color='var(--mute)';else t.style.fontWeight=700;
 hover(t,`${signed(c.effect,2)} ± ${(1.645*c.uncertainty).toFixed(2)} (90%): ${a} with ${b}`);r.append(t)});g.append(r)});
{const W=640,H=230,lo=-12,hi=2,x=q=>90+(q-lo)/(hi-lo)*(W-110),ns='http://www.w3.org/2000/svg',s=document.createElementNS(ns,'svg');s.setAttribute('viewBox',`0 0 ${W} ${H}`);s.style.width='100%';s.style.maxWidth=W+'px';
const a=(t,o,x)=>{const e=document.createElementNS(ns,t);for(const k in o)e.setAttribute(k,o[k]);if(x)e.textContent=x;s.append(e);return e};
for(let q=lo;q<=hi;q+=2){a('line',{x1:x(q),x2:x(q),y1:8,y2:200,stroke:q?'var(--line)':'var(--mute)'});a('text',{x:x(q),y:220,'text-anchor':'middle'},signed(q,0))}
report.overlapBySeason.forEach((d,i)=>{const y=24+i*31;a('text',{x:0,y:y+5},d.season);a('line',{x1:x(d.effect-1.96*d.standard_error),x2:x(d.effect+1.96*d.standard_error),y1:y,y2:y,stroke:'var(--s1)','stroke-width':2});a('circle',{cx:x(d.effect),cy:y,r:5,fill:'var(--s1)'});hover(a('rect',{x:90,y:y-15,width:W-110,height:30,fill:'transparent'}),`${signed(d.effect)} ± ${(1.96*d.standard_error).toFixed(1)} in ${d.season}`)});byId('overlap-by-season').append(s)}
row(byId('skill-group-pairs'),['Player A brings','Player B brings','Effect ± 95%'],'th');report.skillGroupPairs.forEach(d=>row(byId('skill-group-pairs'),[d.group_a,d.group_b,`${signed(d.effect)} ± ${(1.96*d.standard_error).toFixed(1)}`]));
const ss=[...new Set(report.duos.map(d=>d.season))].sort().reverse();ss.forEach(s=>byId('season').append(el('option',s)));
const norm=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase();
function draw(){const t=byId('duo-table');t.replaceChildren();row(t,['Duo','Team','Shared possessions','Overlap per 100','Season total'],'th');const q=norm(byId('search').value);
const r=report.duos.filter(d=>d.season==byId('season').value&&norm(d.player_a+' '+d.player_b+' '+d.team).includes(q)).sort((a,b)=>a[byId('sort-order').value]-b[byId('sort-order').value]);
r.slice(0,20).forEach(d=>row(t,[d.player_a+' + '+d.player_b,d.team,d.shared_offensive_possessions.toLocaleString(),signed(d.predicted_overlap),signed(d.predicted_season_points,0)]));byId('duo-count').textContent=`Showing ${Math.min(20,r.length)} of ${r.length} duos with 500+ shared offensive possessions.`}
['season','search','sort-order'].forEach(i=>byId(i).oninput=draw);draw();
row(byId('checks'),['Check','Result'],'th');[
['Predicts a season it was not trained on (1 = fully, 0 = not at all)',`${checks.unseen_season_slope.toFixed(2)} ± ${(1.96*checks.unseen_season_slope_error).toFixed(2)}`],
[`Fit improvement, real skills vs ${checks.shuffle_count} random reshuffles`,`${checks.fit_improvement_real_skills.toFixed(0)} real; reshuffles average ${checks.fit_improvement_shuffled_average.toFixed(0)}, highest ${checks.fit_improvement_shuffled_highest.toFixed(0)}`],
['On-ball overlap when skills come only from the player\u2019s other seasons',`${signed(checks.on_ball_overlap_using_other_seasons)} ± ${(1.96*checks.on_ball_overlap_using_other_seasons_error).toFixed(1)}`],
['Evidence: several skills per player vs one archetype label (log-likelihood)',`${checks.evidence_offensive_skill_pairs.toFixed(1)} vs ${checks.evidence_single_archetype_pairs.toFixed(1)}`],
['Evidence for defensive skill pairings',`${checks.evidence_defensive_skill_pairs.toFixed(1)}: none detected with blocks, steals and rebounds`],
['Does a duo\u2019s own leftover repeat between odd and even games?',`Barely: correlation ${checks.duo_leftover_correlation_between_halves.toFixed(2)} at 800+ possessions per half`],
].forEach(r=>row(byId('checks'),r));
if(report.currentSeason){const now=report.currentSeason;byId('current-season').textContent=`2026-27 is not shown: its first ${now.games} games give ${signed(now.on_ball_overlap)} ± ${(1.96*now.on_ball_overlap_error).toFixed(1)}, which does not confirm the penalty but is too imprecise to rule it out.`;
row(byId('checks'),['2026-27 so far: on-ball overlap, never seen by the model',`${signed(now.on_ball_overlap)} ± ${(1.96*now.on_ball_overlap_error).toFixed(1)} (inconclusive)`]);
row(byId('checks'),['2026-27 so far: predicts the season (1 = fully, 0 = not at all)',`${now.prediction_slope.toFixed(2)} ± ${(1.96*now.prediction_slope_error).toFixed(2)} (inconclusive)`])}
</script></body></html>"""


def write_report(path, skill_pairs, skill_group_pairs, overlap_by_season, duo_table, checks):
    duo_tables = [duo_table]
    current_duos_file = path.parent / "current_season_predicted_overlap.csv"
    if current_duos_file.exists():
        duo_tables.append(pd.read_csv(current_duos_file))
    current_season_file = path.parent / "current_season_check.json"
    report_data = {
        "currentSeason": json.loads(current_season_file.read_text()) if current_season_file.exists() else None,
        "skills": list(OFFENSIVE_SKILLS),
        "checks": checks,
        "skillPairs": skill_pairs[skill_pairs.side == "offense"].round(3).to_dict("records"),
        "skillGroupPairs": skill_group_pairs.round(3).to_dict("records"),
        "overlapBySeason": overlap_by_season.round(3).to_dict("records"),
        "duos": pd.concat(duo_tables, ignore_index=True).drop(columns=["player_a_id", "player_b_id"]).round(2).to_dict("records"),
    }
    report_json = json.dumps(report_data, ensure_ascii=False).replace("</", "<\\/")
    path.write_text(TEMPLATE.replace("__DATA__", report_json), encoding="utf-8")
