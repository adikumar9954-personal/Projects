"""Builds reports/rating_synergy_report.html from the saved result files.

Usage: python output/rating_synergy_report.py     (a second; run the two rating analyses first)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from output.archetype_synergy_report import REPORTS_FOLDER, TEMPLATE as ARCHETYPE_TEMPLATE

STYLE = ARCHETYPE_TEMPLATE[:ARCHETYPE_TEMPLATE.index("</style>")].replace("<title>Archetype synergy", "<title>Ratings and archetype synergy")

TEMPLATE = STYLE + r"""
#grid td{white-space:nowrap}#grid td small{color:var(--mute)}#grid col.names{width:31%}
@media(max-width:560px){#grid td small{display:block;font-size:10px;line-height:1.1}#grid col.names{width:34%}#grid th{font-size:11px;padding-right:3px}#grid td{height:40px}}
</style></head><body><main>
<h1>A better shooting or defending teammate does not visibly change which archetypes fit together</h1>
<p id="summary"></p><p id="meaning"></p>
<h2>The four patterns tested</h2>
<p class="quiet">Slope: 1 means the pattern predicts seasons it never saw perfectly, 0 means not at all. To pass, it had to be more than 2 standard errors above 0 and the pattern had to beat 95% of shuffles. The last column is the largest typical effect these seasons still allow, in points per 100 possessions for one typical step in a rating.</p>
<div class="scroll"><table id="patterns"></table></div>
<h2>Every archetype beside a better teammate</h2>
<p class="quiet">Points per 100 possessions (± standard error) when a teammate's rating is one typical step higher, compared with what the other archetypes gain from the same teammate. None of these passed, so please don't read single cells as findings. Blue is more than the others gain, red is less. The last column is defense.</p>
<table id="grid"></table><p class="quiet" id="steps"></p>
<h2>Near misses, not findings</h2><ul id="near"></ul>
<h2>The archetype combinations found earlier</h2>
<p class="quiet">Raw estimates for two pure examples, before and after ratings enter the model. If ratings were the real reason, these would shrink toward zero.</p>
<div class="scroll"><table id="earlier"></table></div><p id="earliernote"></p>
<h2>How we know, and what we don't</h2><ul id="knowledge"></ul>
</main><div id="tooltip" role="status"></div><script>
const R=__DATA__,C=R.checks,N=R.current,byId=id=>document.getElementById(id);
const signed=(x,d=1)=>{const t=Math.abs(x).toFixed(d);return(+t===0?'':x>0?'+':'\u2212')+t},percent=x=>Math.round(100*x)+'%';
function el(tag,text,name){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(name)e.className=name;return e}
function row(parent,cells,tag='td',numeric=[]){const r=el('tr');cells.forEach((c,i)=>r.append(el(tag,c,numeric.includes(i)?'number':'')));parent.append(r);return r}
const SHORT={'Free throws':'Free throws','Finishing at the rim':'At the rim','Other two-point shooting':'Other twos','Three-point shooting':'Threes','Defending two-point shots':'Defend twos'};
const LABEL={"offense: archetype + teammate's rating":"Archetype + teammate's shooting rating","offense: rating + teammate's rating":"Shooting rating + teammate's shooting rating","defense: archetype + teammate's rating":"Archetype + teammate's defending rating","defense: rating + teammate's rating":"Defending rating + teammate's defending rating"};
const A="archetype + teammate's rating",find=(k,p,t)=>R.effects.find(e=>e.kind===k&&e.player===p&&e.rating===t),range=e=>`${signed(e.effect-1.96*e.error)} to ${signed(e.effect+1.96*e.error)}`;
const lead=find(A,'Pull-up shooting lead guard','Three-point shooting'),most=C.largest_typical_effect_size_not_ruled_out;
byId('summary').textContent=`Based on ${(C.possessions/1e6).toFixed(2)} million possessions, 2020-21 to 2025-26. I tested ${R.effects.length} combinations of the nine archetypes and five ratings, after accounting for how good all ten players are and which archetypes they are. None of the four patterns passed the rules set beforehand, so there are ${C.findings||'no'} findings.`;
byId('meaning').textContent=`This does not mean good shooters don't matter. Their own value is already counted. It means there is no reliable sign that a good shooter or defender helps some archetypes more than others. For example, there is no sign that a pull-up shooting lead guard gains extra from a more accurate three-point shooter: ${signed(lead.effect)} compared with the other archetypes, with a 95% range of ${range(lead)}.`;
row(byId('patterns'),['Pattern','Slope on unseen seasons','Shuffles beaten','Passed','Largest typical effect still possible'],'th',[1,2,4]);
Object.entries(C.whole_patterns).forEach(([k,p])=>row(byId('patterns'),[LABEL[k],`${signed(p.unseen_season_slope)} ± ${p.unseen_season_slope_error.toFixed(1)}`,percent(p.share_of_shuffles_beaten),p.passes?'Yes':'No',most[k].toFixed(2)],'td',[1,2,4]));
const grid=byId('grid'),groups=el('colgroup');groups.append(el('col',null,'names'));C.ratings.forEach(()=>groups.append(el('col')));grid.append(groups);
const head=el('thead'),headRow=el('tr');headRow.append(el('th'));C.ratings.forEach(n=>{const h=el('th',SHORT[n]);h.title=n;headRow.append(h)});head.append(headRow);grid.append(head);
const tooltip=byId('tooltip');function show(x,y,text){tooltip.textContent=text;tooltip.style.display='block';tooltip.style.left=Math.max(6,Math.min(x+12,innerWidth-tooltip.offsetWidth-8))+'px';tooltip.style.top=Math.max(6,y-tooltip.offsetHeight-12)+'px'}
const largest=Math.max(...R.effects.filter(e=>e.kind===A).map(e=>Math.abs(e.effect))),body=el('tbody');
C.archetypes.forEach(n=>{const r=el('tr');r.append(el('th',n));C.ratings.forEach(t=>{const e=find(A,n,t),c=el('td',signed(e.effect)),tint=`rgba(var(--${e.effect<0?'neg':'pos'}),${(.25*Math.abs(e.effect)/largest).toFixed(2)})`;c.append(el('small',` ± ${e.error.toFixed(1)}`));c.style.color='var(--ink)';c.style.background=`linear-gradient(${tint},${tint}),var(--mid)`;c.tabIndex=0;
const text=`${n} beside a teammate better at ${t.toLowerCase()}: ${signed(e.effect,2)}, 95% range ${range(e)}. Same direction in ${e.seasons} of 6 seasons.`;c.setAttribute('aria-label',text);
c.onpointermove=v=>show(v.clientX,v.clientY,text);c.onfocus=()=>{const b=c.getBoundingClientRect();show(b.left,b.top,text)};c.onpointerleave=c.onblur=()=>tooltip.style.display='none';r.append(c)});body.append(r)});grid.append(body);
byId('steps').textContent='One typical step, in makes per 100 attempts: '+C.ratings.map(n=>`${n.toLowerCase()} ${C.typical_step_in_makes_per_100_attempts[n].toFixed(1)}`).join(', ')+'.';
const strong=R.effects.filter(e=>e.p<.01).length,cut=find(A,'Mid-range shot creator','Finishing at the rim'),mid=find(A,'Mid-range shot creator','Defending two-point shots'),rim=find("rating + teammate's rating",'Finishing at the rim','Finishing at the rim'),dp=C.whole_patterns["defense: archetype + teammate's rating"];
[`Defense by archetype came close. It beat ${percent(dp.share_of_shuffles_beaten)} of shuffles, but its slope on unseen seasons was ${dp.unseen_season_slope.toFixed(2)} ± ${dp.unseen_season_slope_error.toFixed(2)}, just short of the 2 standard errors required. Its strongest cell is mid-range shot creators beside better two-point defenders (${signed(mid.effect,2)} ± ${mid.error.toFixed(2)}), which had the same direction in only ${mid.seasons} of 6 seasons; 5 were needed.`,
`Two good rim finishers together (${signed(rim.effect,2)} ± ${rim.error.toFixed(2)}) had the same direction in ${rim.seasons} of 6 seasons, but it did not survive the correction for testing 46 offensive combinations, and its pattern failed on unseen seasons.`,
`Mid-range shot creators beside better rim finishers (${signed(cut.effect,2)} ± ${cut.error.toFixed(2)}) had the same direction in ${cut.seasons} of 6 seasons, but did not survive the correction either, and its pattern also failed.`,
`${strong} of the ${R.effects.length} combinations are strong enough that luck alone would produce about ${(.01*R.effects.length).toFixed(1)} like them. That is a reason to recheck them with more seasons, not to believe them now: the patterns they belong to did not reliably predict seasons they had not seen.`].forEach(t=>byId('near').append(el('li',t)));
row(byId('earlier'),['Combination','Before','With ratings'],'th',[1,2]);
C.earlier_archetype_findings.forEach(e=>row(byId('earlier'),[e.archetype_a===e.archetype_b?`Two of: ${e.archetype_a}`:`${e.archetype_a} + ${e.archetype_b}`,`${signed(e.effect)} ± ${e.standard_error.toFixed(1)}`,`${signed(e.with_ratings)} ± ${e.with_ratings_error.toFixed(1)}`],'td',[1,2]));
const weak=C.earlier_archetype_findings.filter(e=>Math.abs(e.with_ratings)<1.96*e.with_ratings_error).length,same=C.earlier_archetype_findings.every(e=>e.effect*e.with_ratings>0);
byId('earliernote').textContent=`${same?'All seven keep their direction and most of their size':'Not all seven keep their direction'}, so the ratings do not explain them away. The margins are wider because the model now has more to separate, and ${7-weak} of the 7 are still clearly different from zero.`;
const P=N.patterns,now=k=>`${signed(P[k].prediction_slope)} ± ${P[k].prediction_slope_error.toFixed(1)}`,S=C.share_of_possessions_with_ratings;
[`Ratings come only from a player's other seasons. This season's makes are part of this season's points, so using them would find “synergy” that is just the result itself. The cost: a player who truly improved or declined this year is rated on past form, which makes effects look smaller.`,
`${percent(S['all ten players'])} of possessions have all ten players rated this way (${percent(S['all five on offense'])} have all five on offense). The others count as average.`,
`A player who never shoots threes is rated average at them, because there is nothing to judge. The archetypes already capture who doesn't shoot them.`,
`Simulated seasons with planted effects were recovered without bias, and the margins were honest (errors spread ${C.simulations.spread_of_errors_in_standard_errors.toFixed(2)} times the stated margin, where 1 is right).`,
`2026-27 cannot settle it yet. Over ${N.games} games, frozen offensive predictions have slopes of ${now(A)} and ${now("rating + teammate's rating")}.`,
`Ratings cover the type and distance of shots, not how closely they were guarded. Defense covers only shots where the player was the listed defender.`,
`Three-way combinations, such as a lead guard with an accurate spot-up shooter compared with an inaccurate one, were not tested one by one. There are 324 and too little data for each.`,
`“Not shown” is not “proven zero”. Typical effects up to the last column of the first table could still exist, and a single combination could be larger.`,
`Because no offensive pattern passed, there is no new list of duos. The archetype report's duo predictions still stand.`
].forEach(t=>byId('knowledge').append(el('li',t)));
</script></body></html>"""


def main():
    effects = pd.read_csv(REPORTS_FOLDER / "rating_pair_effects.csv")
    data = {"checks": json.loads((REPORTS_FOLDER / "rating_synergy_checks.json").read_text()),
            "current": json.loads((REPORTS_FOLDER / "rating_synergy_current_season.json").read_text()),
            "effects": [{"kind": row.kind, "player": row.player, "rating": row.teammate_rating, "effect": row.effect,
                         "error": row.standard_error, "p": row.p_value, "seasons": row.seasons_with_same_sign} for row in effects.itertuples()]}
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (REPORTS_FOLDER / "rating_synergy_report.html").write_text(TEMPLATE.replace("__DATA__", text), encoding="utf-8")


if __name__ == "__main__":
    main()
