"""Builds reports/role_overlap_report.html from the saved result files.

Usage: python output/role_overlap_report.py     (a second; run run_role_overlap.py first)
"""
import json
from pathlib import Path

import pandas as pd

REPORTS_FOLDER = Path(__file__).resolve().parents[1] / "reports"
ROLE_FILE = REPORTS_FOLDER.parents[1] / "nba_player_archetypes" / "reports" / "broad_role_descriptions.csv"
DUO_COLUMNS = ["team", "player_a", "player_b", "minutes_together", "shot_creator_a", "shot_creator_b", "offense_a", "offense_b",
               "predicted_difference", "defense_a", "defense_b", "combined_rating", "low", "high", "beyond_predicted"]

TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Two-player synergy</title><style>
:root{color-scheme:light;--page:#fff;--ink:#191919;--mute:#666;--line:#e2e2e2;--soft:#f6f6f6;--learned:#257de0;--tested:#f47230}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#191919;--ink:#efefef;--mute:#9c9c9c;--line:#383838;--soft:#242424;--learned:#338ced;--tested:#e76624}}
*{box-sizing:border-box}body{background:var(--page);color:var(--ink);font:16px/1.55 system-ui,sans-serif;margin:0}
main{max-width:820px;margin:0 auto;padding:36px 16px 80px}h1{font-size:27px;line-height:1.25;margin:0 0 12px}
h2{font-size:20px;margin:44px 0 6px}p{margin:6px 0 14px;max-width:70ch}.quiet{color:var(--mute);font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;width:100%}
th,td{padding:7px 8px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mute);font-weight:500}
.number{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.where{display:block;color:var(--mute);font-size:13px}
.total td{font-weight:650;border-bottom:0}ol,ul{padding-left:22px}li{margin:8px 0;max-width:72ch}
#duos tbody tr{cursor:pointer}#duos tbody tr:hover,#duos tbody tr[aria-selected=true]{background:var(--soft)}
#duos button{all:unset;cursor:pointer}#duos button:focus-visible{outline:2px solid var(--learned);outline-offset:2px}
input,select{font:inherit;font-size:15px;padding:7px 9px;background:var(--page);color:var(--ink);border:1px solid var(--mute);border-radius:6px;margin:0 8px 10px 0;max-width:100%}
svg{display:block;width:100%;height:auto}svg text{fill:var(--ink);font-size:14px}svg .axis{fill:var(--mute);font-size:13px}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;margin:4px 0 8px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
#tooltip{position:fixed;pointer-events:none;background:var(--ink);color:var(--page);font-size:13px;padding:7px 10px;border-radius:6px;display:none;max-width:270px}
details{margin:10px 0}summary{cursor:pointer;color:var(--mute);font-size:14px}
@media(max-width:560px){th,td{padding:7px 5px}#duos .wide{display:none}th.number{white-space:normal}}
</style></head><body><main>
<h1>Two shot creators are worth less together than the sum of the two. No other pairing of roles held up.</h1>
<p id="summary"></p>
<h2>How it works, with one duo</h2>
<p class="quiet">Pick any other duo in the table further down and these steps change with it.</p>
<ol id="steps"></ol>
<div class="scroll"><table id="worked"></table></div>
<p class="quiet" id="worked-note"></p>
<h2>The four roles</h2>
<p>Every player is a mix of four roles that adds up to 100%. They come from the same comparison of playing styles as the nine archetypes, with fewer groups. Four is the most that come back the same when the players are redrawn. Nobody grouped them by hand.</p>
<div class="scroll"><table id="roles"></table></div>
<h2>Does sharing a role cost points?</h2>
<p>The size was learned on 2020-21 to 2025-26. Predictions and pass rules were then saved before the 2014-15 to 2019-20 results were opened. Those six seasons had never been used in this project.</p>
<div class="legend"><span><i style="background:var(--learned)"></i>Learned, 2020-21 to 2025-26</span><span><i style="background:var(--tested)"></i>Tested, 2014-15 to 2019-20</span></div>
<svg id="chart" role="img" aria-label="Points per 100 possessions when two pure players of the same role share the floor, learned and tested"></svg>
<p class="quiet">Points per 100 possessions when two players who are 100% the same role share the floor, compared with two players in different roles. Lines are 95% ranges.</p>
<details><summary>Show as a table</summary><div class="scroll"><table id="tested"></table></div></details>
<ul id="verdicts"></ul>
<h2>What was corrected after the test</h2>
<p id="correction"></p>
<div class="scroll"><table id="versions"></table></div>
<p class="quiet" id="versions-note"></p>
<h2>Why two shot creators cost points</h2>
<div id="why"></div>
<div class="scroll"><table id="reasons"></table></div>
<p class="quiet">Shot-making is measured against what the league scores on the same kind of shot from the same distance. How open a shot was is not in the data. The breakdown by player was found after the test, by looking, so it is less certain than the main result.</p>
<h2>What a whole duo is worth</h2>
<p>Both players' own offense and defense, plus the overlap, in points per 100 possessions against two average players. These are today's duos and how good they are now. Select a duo to see its steps above.</p>
<div><select id="team" aria-label="Team"></select><select id="order" aria-label="Order"><option value="best">Highest whole duo</option><option value="overlap">Most overlap</option><option value="worst">Lowest whole duo</option></select><input id="search" type="search" placeholder="Player" aria-label="Player"></div>
<div class="scroll"><table id="duos"></table></div><p class="quiet" id="duo-count"></p>
<h2>How far to trust this</h2><ul id="trust"></ul>
<h2>What was dropped, and why</h2><ul id="dropped"></ul>
</main><div id="tooltip" role="status"></div><script>
const report=__DATA__,byId=id=>document.getElementById(id);
const signed=(x,d=1)=>{const t=Math.abs(x).toFixed(d);return(+t===0?'':x>0?'+':'\u2212')+t},percent=x=>Math.round(100*x)+'%',range=(a,b)=>`${signed(a)} to ${signed(b)}`;
function el(tag,text,name){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(name)e.className=name;return e}
function row(parent,cells,tag='td',numeric=[]){const r=el('tr');cells.forEach((c,i)=>r.append(el(tag,c,numeric.includes(i)?'number':'')));parent.append(r);return r}
function items(id,list){byId(id).replaceChildren(...list.map(t=>el('li',t)))}
const {predictions,test,checks,reasons,duoChecks,duos,revised}=report,versions=Object.entries(revised.both_periods),sizes=versions.map(v=>Math.abs(v[1].effects[0])),overlap=duoChecks.creator_overlap,usual=duoChecks.average_shot_creator_share;
const learnedLabel='2020-21 to 2025-26',testedLabel='2014-15 to 2019-20',whole=test.whole_pattern;
const S=0,A=1,B=2,N=3,CA=4,CB=5,OA=6,OB=7,OV=8,DA=9,DB=10,W=11,LO=12,HI=13,BY=14;
byId('summary').textContent=`Two pure shot creators cost about ${Math.abs(overlap[0]).toFixed(0)} points per 100 possessions compared with pairing them with other roles (${Math.min(...sizes).toFixed(1)} to ${Math.max(...sizes).toFixed(1)}, depending on how single players are rated). Real players are mixes, so the most overlapping duos lose about ${Math.abs(duoChecks.difference.lowest_predicted).toFixed(1)}. It was negative in all twelve seasons, 2014-15 to 2025-26. Star duos can still be excellent, because their own value is usually larger than the overlap.`;
let chosen=duos.find(d=>[d[A],d[B]].some(n=>n.startsWith('LeBron'))&&[d[A],d[B]].some(n=>n.startsWith('Luka')))||duos[0];
function explain(){const d=chosen;
items('steps',[`Roles: ${d[A]} was ${percent(d[CA])} shot creator in 2025-26, ${d[B]} ${percent(d[CB])}. Weighted by time on the floor, the average is ${percent(usual)}.`,
`Own value: from every possession either played since 2020-21, the model works out what each adds now while allowing for the other nine players, home court and the score. A game counts half as much for every ${duoChecks.seasons_until_a_game_counts_half} seasons that have passed since. Small samples are pulled toward what is usual for that much playing time.`,
`Overlap: ${signed(overlap[0])} points \u00d7 (${percent(d[CA])} \u2212 ${percent(usual)}) \u00d7 (${percent(d[CB])} \u2212 ${percent(usual)}) = ${signed(d[OV])}.`+(d[OV]>.05?' It is a plus because one creates more than average and the other less.':d[OV]<-.05?' It is a minus because both differ from the average in the same direction.':''),
`Beyond that: what the two did together that neither their own value nor the overlap explains. It is pulled hard toward zero, because one duo's results are mostly luck.`,
`Whole duo: add the six numbers. The range shows how unsure the total is.`]);
const t=byId('worked');t.replaceChildren();row(t,[`${d[A]} + ${d[B]}`,'Points per 100'],'th',[1]);
[[`${d[A]}, offense`,OA],[`${d[B]}, offense`,OB],['Overlap of shot creation',OV],['Beyond that',BY],[`${d[A]}, defense`,DA],[`${d[B]}, defense`,DB]].forEach(([l,i])=>row(t,[l,signed(d[i])],'td',[1]));
row(t,['Whole duo',signed(d[W])],'td',[1]).className='total';
byId('worked-note').textContent=`95% range ${range(d[LO],d[HI])}, from ${Math.floor(d[N]).toLocaleString('en-US')} minutes together since 2020-21. Plus is always good, on defense too.`}
explain();
row(byId('roles'),['Role','Average share','Players closest to it'],'th',[1]);report.roles.forEach(r=>row(byId('roles'),[r.role,percent(r.share),r.players],'td',[1]));
const tooltip=byId('tooltip');function show(x,y,text){tooltip.textContent=text;tooltip.style.display='block';tooltip.style.left=Math.max(6,Math.min(x+12,innerWidth-tooltip.offsetWidth-8))+'px';tooltip.style.top=Math.max(6,y-tooltip.offsetHeight-12)+'px'}
function chart(){const narrow=innerWidth<600,w=narrow?360:760,left=narrow?8:160,top=narrow?8:6,step=narrow?74:56,h=top+4*step+34,svg=byId('chart'),ns='http://www.w3.org/2000/svg';
const make=(tag,a,text)=>{const e=document.createElementNS(ns,tag);for(const k in a)e.setAttribute(k,a[k]);if(text!=null)e.textContent=text;svg.append(e);return e},min=-10,max=4,x=v=>left+(v-min)/(max-min)*(w-left-12);
svg.replaceChildren();svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
for(let v=min;v<=max;v+=2){make('line',{x1:x(v),x2:x(v),y1:top,y2:h-28,stroke:v?'var(--line)':'var(--mute)','stroke-width':1});make('text',{x:x(v),y:h-10,'text-anchor':'middle',class:'axis'},signed(v,0))}
predictions.roles.forEach((role,i)=>{const base=top+i*step+(narrow?38:step/2);make('text',narrow?{x:left,y:base-20}:{x:0,y:base+5},role);
[[predictions.effects[i],predictions.standard_errors[i],'--learned',-8,'Learned'],[test.roles[i].found,test.roles[i].standard_error,'--tested',8,'Tested']].forEach(([e,s,c,dy,l])=>{const y=base+dy;
make('line',{x1:x(e-1.96*s),x2:x(e+1.96*s),y1:y,y2:y,stroke:`var(${c})`,'stroke-width':2,'stroke-linecap':'round'});make('circle',{cx:x(e),cy:y,r:5,fill:`var(${c})`,stroke:'var(--page)','stroke-width':2});
const hit=make('rect',{x:x(e-1.96*s)-6,y:y-8,width:x(e+1.96*s)-x(e-1.96*s)+12,height:16,fill:'transparent',tabindex:0}),text=`${role}, ${l.toLowerCase()}: ${signed(e)}, 95% range ${range(e-1.96*s,e+1.96*s)}`;hit.setAttribute('aria-label',text);
hit.onpointermove=v=>show(v.clientX,v.clientY,text);hit.onfocus=()=>{const b=hit.getBoundingClientRect();show(b.left,b.top,text)};hit.onpointerleave=hit.onblur=()=>tooltip.style.display='none'})})}
chart();let wide=innerWidth<600;addEventListener('resize',()=>{if(wide!==innerWidth<600){wide=innerWidth<600;chart()}});
row(byId('tested'),['Two players of the same role','Learned','Tested','Result'],'th',[1,2]);
test.roles.forEach((r,i)=>row(byId('tested'),[r.role,`${signed(r.predicted)} \u00b1 ${(1.96*predictions.standard_errors[i]).toFixed(1)}`,`${signed(r.found)} \u00b1 ${(1.96*r.standard_error).toFixed(1)}`,r.confirmed===null?'No prediction made':r.confirmed?'Confirmed':'Not confirmed'],'td',[1,2]));
const creators=test.roles[0],shooters=test.roles[1];
items('verdicts',[`Shot creators: confirmed. Predicted ${signed(creators.predicted)}, found ${signed(creators.found)}.`,
`Spot-up shooters: not confirmed. The ${signed(shooters.predicted)} learned on recent seasons was ${signed(shooters.found)} in the test, so please don't treat it as real.`,
`Perimeter defenders and big men: nothing clear in either period.`,
`All four predictions together: ${percent(whole.share_seen)} of the predicted effect showed up (95% range ${percent(whole.range[0])} to ${percent(whole.range[1])}).`]);
const early=revised[testedLabel],late=revised[learnedLabel],perLog=late.points_per_log_possession;
byId('correction').textContent=`The model used to start every player at league average. But players with little playing time are clearly worse: doubling the playing time goes with ${signed(perLog.scored*Math.LN2)} points scored and ${signed(perLog.allowed*Math.LN2)} allowed per 100 possessions. Starting players from their playing time predicts unseen games better in both periods and makes the overlap smaller. It stays negative in all twelve seasons. Playing time is partly a result of playing well, so the first row may correct too much; the others show what happens without it.`;
row(byId('versions'),['How single players are rated',learnedLabel,testedLabel,'Both'],'th',[1,2,3]);const cell=v=>`${signed(v.effects[0])} \u00b1 ${(1.96*v.standard_errors[0]).toFixed(1)}`;
versions.forEach(([k,v])=>row(byId('versions'),[k[0].toUpperCase()+k.slice(1),cell(late.versions[k]),cell(early.versions[k]),cell(v)],'td',[1,2,3]));
byId('versions-note').textContent=`Points per 100 possessions for two pure shot creators, with 95% margins. The test above is shown as it was run. This correction came later, so it is a repair and not a second confirmation. Duo totals on this page start players from their playing time and use ${signed(overlap[0])}: the table estimates all four roles' overlaps at once, while the totals keep only the one that held up.`;
const recent=reasons[learnedLabel],older=reasons[testedLabel],find=(r,w)=>r.shots.find(s=>s.what===w),self=(r,i)=>r.same_shooter[i];
const made=test.reasons.find(r=>r.part==='shots_going_in'),lost=test.reasons.find(r=>r.part==='turnovers');
[`Mostly because shots go in less often than the two players' values add up to. That was predicted (${signed(made.predicted)}) and confirmed (${signed(made.found)}). The shots themselves are no worse in kind or distance. More turnovers was also predicted (${signed(lost.predicted)}) but did not hold up (${signed(lost.found)}).`,
`There is one ball. The same creator takes about ${Math.abs(self(recent,0).one_to_two_creators).toFixed(0)} fewer shots per 100 possessions when his teammates bring a lot of shot creation instead of a little. We see no drop in his accuracy.`,
`The missing points are in their teammates' shots. Teammates do shoot better beside creators, but two creators do not help them as much as the sum of the two would suggest.`].forEach(t=>byId('why').append(el('p',t)));
row(byId('reasons'),['Two pure shot creators, against the sum of the two','2020-21 to 2025-26','2014-15 to 2019-20'],'th',[1,2]);
[['points above expected, all shots','Points from making or missing shots'],['points above expected, shots by the creators','\u2003on the creators\u2019 own shots'],['points above expected, shots by their teammates','\u2003on their teammates\u2019 shots'],['shots taken by the creators','Shots the creators take'],['shots taken by their teammates','Shots their teammates take']].forEach(([k,l])=>row(byId('reasons'),[l,...[recent,older].map(r=>{const s=find(r,k);return `${signed(s.change)} \u00b1 ${(1.96*s.standard_error).toFixed(1)}`})],'td',[1,2]));
byId('team').append(new Option('All teams',''));[...new Set(duos.map(d=>d[S]))].sort().forEach(s=>byId('team').append(new Option(s,s)));
const plain=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase(),orders={best:(a,b)=>b[W]-a[W],worst:(a,b)=>a[W]-b[W],overlap:(a,b)=>a[OV]-b[OV]};
function draw(){const s=byId('team').value,words=plain(byId('search').value).split(/\s+/).filter(Boolean),t=byId('duos');
const list=duos.filter(d=>(!s||d[S]===s)&&words.every(w=>plain(d[A]+' '+d[B]).includes(w))).sort(orders[byId('order').value]);t.replaceChildren();
const head=el('thead');row(head,['Duo','Offense, both','Overlap','Beyond that','Defense, both','Whole duo','95% range'],'th',[1,2,3,4,5,6]);t.append(head);const body=el('tbody');t.append(body);
list.slice(0,20).forEach(d=>{const r=row(body,['',signed(d[OA]+d[OB]),signed(d[OV]),signed(d[BY]),signed(d[DA]+d[DB]),signed(d[W]),range(d[LO],d[HI])],'td',[1,2,3,4,5,6]),b=el('button',`${d[A]} + ${d[B]}`);r.firstChild.append(b,el('span',`${d[S]}, ${Math.floor(d[N]).toLocaleString('en-US')} minutes together`,'where'));
r.setAttribute('aria-selected',d===chosen);r.onclick=()=>{chosen=d;explain();[...body.children].forEach(c=>c.setAttribute('aria-selected',c===r));byId('steps').scrollIntoView({block:'center',behavior:'smooth'})};[1,3,4].forEach(i=>r.children[i].classList.add('wide'))});
[1,3,4].forEach(i=>head.firstChild.children[i].classList.add('wide'));
byId('duo-count').textContent=list.length?`Showing ${Math.min(20,list.length)} of ${list.length.toLocaleString('en-US')} duos with ${duoChecks.fewest_minutes_of_main_duos}+ minutes together since 2020-21, at least ${duoChecks.fewest_minutes_in_2025_26} of them in 2025-26.`:'No duo matches. Try another team or spelling.'}
byId('team').oninput=byId('search').oninput=byId('order').oninput=draw;draw();
const next=duoChecks.next_quarter['as used'],talent=late.next_to_talent,clock=late.next_to_game_situation;
items('trust',[`The duo totals hold up fairly well on games the model had not seen. Rated before a quarter of a season, a 1-point difference between two duos was worth ${next.share_of_a_gap_that_shows_up.toFixed(2)} points in that quarter, and ${percent(next.share_inside_95_percent_margin)} of results fell inside the 95% range after allowing for chance.`,
`They are still imprecise. A typical range is \u00b1${duoChecks.combined_rating.typical_95_percent_margin.toFixed(0)} points, and only ${percent(duoChecks.combined_rating.clearly_better_than_two_average_players)} of duos are clearly better than two average players. Don't read much into small gaps in the ranking.`,
`It is not just that good players fail to add up. On recent seasons the overlap is ${signed(late.versions['starting from playing time'].effects[0])}. It is ${signed(talent.effects[0])} when the product of the two players' own values is counted too, and at ${signed(clock.effects[0])} when only possessions at the same score and time of the game are compared.`,
`For 2014-15 to 2019-20 the roles are estimated from shot locations, assists, rebounds, fouls and similar counts. On players the estimate had not seen, that recovers ${percent(checks.estimated_roles.recovery['Shot creator'])} of the differences in shot creation, but only ${percent(checks.estimated_roles.recovery['Perimeter defender'])} for perimeter defenders.`,
`Only same against different roles can be compared. Because shares add up to 100%, the data cannot say whether a role suits everybody.`,
`Coaches choose who plays together, so this shows what tends to happen, not what would happen if any two players were paired.`]);
items('dropped',[`The 45 archetype combinations. Too many questions for the data; seven had looked real, including two among shot creators and one between spot-up shooters. Only the shot-creator part held up here. The nine archetypes themselves are unchanged and still describe players.`,
`Defensive pairs. Nothing reliable was ever found.`,`Whether a better shooter fits a creator better, beyond their own value. Four questions about three-point shooting and finishing, tested the same clean way: none stood out on recent seasons, and none did on the older ones. Beside a pure creator, a teammate who is one typical step better from three changes the fit by at most about ${Math.max(...report.revisedRatings.both_periods[0].range.map(Math.abs)).toFixed(1)} points either way.`,`Defending ratings. Whom a player guards is not recorded here before 2020-21, so there can be no clean test.`,`The 2026-27 check. Too few games to settle anything yet.`,
`Which different roles suit each other. A faint pattern in recent seasons did not show up in the test.`]);
</script></body></html>"""


def read(name):
    return json.loads((REPORTS_FOLDER / f"{name}.json").read_text(encoding="utf-8"))


def main():
    descriptions = pd.read_csv(ROLE_FILE)
    roles = [{"role": row.role, "share": row.average_share_of_a_player, "players": ", ".join(row.closest_players.split("; ")[:3])}
             for row in descriptions.itertuples()]
    duos = pd.read_csv(REPORTS_FOLDER / "duo_ratings.csv")
    duos = duos[duos.minutes_together >= read("duo_ratings_checks")["fewest_minutes_of_main_duos"]]
    margin = 1.96 * duos.combined_rating_error
    duos = duos.assign(low=duos.combined_rating - margin, high=duos.combined_rating + margin)[DUO_COLUMNS].round(2)
    data = {"predictions": read("role_overlap_predictions"), "test": read("role_overlap_clean_test"), "checks": read("role_overlap_checks"),
            "reasons": read("role_overlap_reasons"), "ratings": read("ratings_beside_roles_clean_test"), "duoChecks": read("duo_ratings_checks"), "revised": read("role_overlap_revised"),
            "revisedRatings": read("ratings_beside_roles_revised"), "roles": roles, "duos": duos.values.tolist()}
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (REPORTS_FOLDER / "role_overlap_report.html").write_text(TEMPLATE.replace("__DATA__", text), encoding="utf-8")


if __name__ == "__main__":
    main()
