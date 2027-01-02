"""Builds reports/archetype_synergy_report.html from the saved result files.

Usage: python output/archetype_synergy_report.py     (a second; run the two analyses first)
"""
import json
import sys
from pathlib import Path

import pandas as pd

REPORTS_FOLDER = Path(__file__).resolve().parents[1] / "reports"

TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Archetype synergy</title><style>
:root{color-scheme:light;--page:#fff;--ink:#191919;--mute:#666;--line:#e2e2e2;--neg:236,70,71;--pos:37,125,224;--mid:#efefef}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#191919;--ink:#efefef;--mute:#9c9c9c;--line:#383838;--neg:235,98,99;--pos:51,140,237;--mid:#2b2b2b}}
*{box-sizing:border-box}body{background:var(--page);color:var(--ink);font:16px/1.55 system-ui,sans-serif;margin:0}
main{max-width:880px;margin:0 auto;padding:36px 16px 80px}h1{font-size:27px;line-height:1.25;margin:0 0 12px}
h2{font-size:20px;margin:44px 0 6px}p{margin:6px 0 14px;max-width:70ch}.quiet{color:var(--mute);font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;width:100%}
th,td{padding:7px 8px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mute);font-weight:500}
.number{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
#grid{table-layout:fixed}#grid th{border:0;font-size:13px;padding:4px 6px 4px 0;vertical-align:middle}#grid thead th{text-align:center;padding:4px 0}
#grid col.names{width:33%}#grid td{text-align:center;vertical-align:middle;height:42px;padding:0;border:2px solid var(--page);font-size:13px;font-variant-numeric:tabular-nums;background:var(--mid);color:var(--mute)}
#grid td.finding{color:var(--ink);font-weight:650;outline:2px solid var(--ink);outline-offset:-3px}#grid td:focus{outline:2px solid var(--mute);outline-offset:-2px}
.unclear td{color:var(--mute)}.where{display:block;color:var(--mute);font-size:13px}label{font-size:14px;white-space:nowrap}input[type=checkbox]{margin:0 4px 0 0}
@media(max-width:560px){th.number{white-space:normal}th,td{padding:7px 5px}#grid .full{display:none}#grid col.names{width:26px}#grid td{height:36px;font-size:11px}}
@media(min-width:561px){#key{display:none}}#key{padding-left:22px;font-size:14px}
input,select{font:inherit;font-size:15px;padding:7px 9px;background:var(--page);color:var(--ink);border:1px solid var(--mute);border-radius:6px;margin:0 8px 10px 0;max-width:100%}
#tooltip{position:fixed;pointer-events:none;background:var(--ink);color:var(--page);font-size:13px;padding:7px 10px;border-radius:6px;display:none;max-width:270px}
li{margin:7px 0;max-width:72ch}</style></head><body><main>
<h1>Lead guards overlap with each other and with mid-range creators, and spot-up shooters overlap with each other. Shooters fit best beside lead guards and post-scoring big men.</h1>
<p id="summary"></p>
<h2>The combinations that passed every test</h2>
<p class="quiet">Points per 100 possessions, for two pure examples of each archetype. Real players are blends, so real duos see a fraction of this. “Best guess” is pulled toward zero to allow for luck; the raw estimate is shown with its standard error.</p>
<div class="scroll"><table id="findings"></table></div>
<h2>All 45 combinations on offense</h2>
<p class="quiet">Best guesses. Outlined and bold: passed every test. Grey text: not distinguishable from zero, so please don't read those as findings. Blue is better than usual, red is worse.</p>
<table id="grid"></table><ol id="key"></ol>
<p><b>What “better” means here:</b> better than <i>these two archetypes' usual combinations</i>, after accounting for how good all ten players are. It does not say one archetype is worth more than another.</p>
<h2>Look up a duo</h2>
<p class="quiet">Sorted by most predicted overlap. Grey duos cannot be told apart from zero; tick the box to hide them. This is a prediction from the two players' archetypes, not how the duo actually did, and a pair of stars can overlap and still be excellent. Only duos with 500+ shared offensive possessions. 2026-27 uses blends from earlier seasons, so duos with a rookie are missing.</p>
<div><select id="season" aria-label="Season"></select><input id="search" type="search" placeholder="Player or team" aria-label="Player or team"> <label><input id="clear-only" type="checkbox" checked> Only duos clearly different from zero</label></div>
<div class="scroll"><table id="duos"></table></div><p class="quiet" id="duo-count"></p>
<h2>How we know, and what we don't</h2><ul id="knowledge"></ul>
</main><div id="tooltip" role="status"></div><script>
const report=__DATA__,byId=id=>document.getElementById(id),checks=report.checks,names=checks.archetypes;
const signed=(x,d=1)=>{const t=Math.abs(x).toFixed(d);return(+t===0?'':x>0?'+':'\u2212')+t},percent=x=>Math.round(100*x)+'%';
function el(tag,text,name){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(name)e.className=name;return e}
function row(parent,cells,tag='td',numeric=[]){const r=el('tr');cells.forEach((c,i)=>r.append(el(tag,c,numeric.includes(i)?'number':'')));parent.append(r);return r}
const offense=checks.whole_pattern.offense,defense=checks.whole_pattern.defense,current=report.current;
const effects=report.effects,findings=effects.filter(e=>e.finding).sort((a,b)=>a.guess-b.guess);
const pair=(a,b)=>a===b?`Two of: ${names[a]}`:`${names[a]} + ${names[b]}`;
byId('summary').textContent=`Based on ${(checks.possessions/1e6).toFixed(2)} million possessions, 2020-21 to 2025-26, using the nine unsupervised archetypes as blends. ${findings.length} of 45 offensive combinations hold up. No defensive combination does.`;
row(byId('findings'),['Combination','Best guess','Raw estimate','Seasons agreeing'],'th',[1,2,3]);
findings.forEach(e=>row(byId('findings'),[pair(e.a,e.b),signed(e.guess),`${signed(e.raw)} ± ${e.error.toFixed(1)}`,`${e.seasons} of 6`],'td',[1,2,3]));
const grid=byId('grid'),groups=el('colgroup');names.forEach((_,i)=>{if(!i)groups.append(el('col',null,'names'));groups.append(el('col'))});grid.append(groups);
const head=el('thead'),headRow=el('tr');headRow.append(el('th'));names.forEach((n,i)=>{const h=el('th',i+1);h.title=n;headRow.append(h)});head.append(headRow);grid.append(head);
const lookup={};effects.forEach(e=>{lookup[e.a+'-'+e.b]=lookup[e.b+'-'+e.a]=e});const largest=Math.max(...effects.map(e=>Math.abs(e.guess)));
const tooltip=byId('tooltip');function show(x,y,text){tooltip.textContent=text;tooltip.style.display='block';tooltip.style.left=Math.max(6,Math.min(x+12,innerWidth-tooltip.offsetWidth-8))+'px';tooltip.style.top=Math.max(6,y-tooltip.offsetHeight-12)+'px'}
const body=el('tbody');names.forEach((n,i)=>{const r=el('tr'),h=el('th',`${i+1}`);h.append(el('span','. '+n,'full'));r.append(h);
names.forEach((_,j)=>{const e=lookup[i+'-'+j],c=el('td',signed(e.guess),e.finding?'finding':'');const strength=Math.abs(e.guess)/largest*(e.finding?.75:.22);
c.style.background=`linear-gradient(rgba(var(--${e.guess<0?'neg':'pos'}),${strength.toFixed(2)}),rgba(var(--${e.guess<0?'neg':'pos'}),${strength.toFixed(2)})),var(--mid)`;c.tabIndex=0;
const text=`${pair(i,j)}: best guess ${signed(e.guess)}, raw ${signed(e.raw)} ± ${e.error.toFixed(1)}. ${e.finding?'Passed every test.':'Not distinguishable from zero.'}`;c.setAttribute('aria-label',text);
c.onpointermove=v=>show(v.clientX,v.clientY,text);c.onfocus=()=>{const b=c.getBoundingClientRect();show(b.left,b.top,text)};c.onpointerleave=c.onblur=()=>tooltip.style.display='none';r.append(c)});body.append(r)});grid.append(body);
names.forEach(n=>byId('key').append(el('li',n)));
const seasons=[...new Set(report.duos.map(d=>d[0]))].sort().reverse();byId('season').append(new Option('All seasons',''));seasons.forEach(s=>byId('season').append(new Option(s,s)));byId('season').value=seasons[0];
const plain=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase();
function draw(){const s=byId('season').value,words=plain(byId('search').value).split(/\s+/).filter(Boolean),t=byId('duos');
const list=report.duos.filter(d=>(!s||d[0]===s)&&(d[7]||!byId('clear-only').checked)&&words.every(w=>plain(d[1]+' '+d[2]+' '+d[3]).includes(w))).sort((a,b)=>a[5]-b[5]);
t.replaceChildren();row(t,['Duo','Shared possessions','Predicted per 100'],'th',[1,2]);
list.slice(0,20).forEach(d=>{const r=row(t,[`${d[2]} + ${d[3]}`,d[4].toLocaleString('en-US'),`${signed(d[5])} ± ${d[6].toFixed(1)}`],'td',[1,2]);r.firstChild.append(el('span',`${d[1]}, ${d[0]}`,'where'));if(!d[7])r.className='unclear'});
byId('duo-count').textContent=list.length?`Showing ${Math.min(20,list.length)} of ${list.length.toLocaleString('en-US')} duos.`:'No duo matches. Untick the box to include duos close to zero, or try another season or spelling.'}
byId('season').oninput=byId('search').oninput=byId('clear-only').oninput=draw;draw();
const skills=checks.compared_with_hand_picked_skills,others=checks.other_numbers_of_archetypes,low=current.prediction_slope-1.96*current.prediction_slope_error,high=current.prediction_slope+1.96*current.prediction_slope_error;
[`The offensive pattern predicts seasons it was not trained on: slope ${offense.unseen_season_slope.toFixed(2)} ± ${offense.unseen_season_slope_error.toFixed(2)}, where 1 is a perfect pattern and 0 is none.`,
`It fits better than all ${200} versions in which blends were reshuffled between players.`,
`Each listed combination also survived a correction for testing 45 at once, had the same sign in at least five of six seasons, and kept its sign when blends came only from a player's other seasons. With this correction, about one in ten listed combinations could still be luck.`,
`2026-27 agrees so far but does not prove it. Predictions frozen beforehand have a slope of ${current.prediction_slope.toFixed(2)}, with a 95% range of ${signed(low)} to ${signed(high)}, over ${current.games} games.`,
`Defense: nothing found. The defensive pattern did not predict unseen seasons (slope ${signed(defense.unseen_season_slope)} ± ${defense.unseen_season_slope_error.toFixed(1)}). The archetypes capture whom a player guards, not how well, so this is “not found”, not “does not exist”.`,
`This is not independent proof of the earlier on-ball overlap result. Both use the same six seasons and largely describe the same thing: once either is in the model, the other adds almost nothing. The hand-picked skills fit these seasons somewhat better (evidence ${skills.skill_pairs_alone.toFixed(0)} against ${skills.archetype_pairs_alone.toFixed(0)}).`,
`Using ${others.map(o=>o.number_of_archetypes).join(' or ')} archetypes instead of nine gives similar predictions for lineups (correlation ${others.map(o=>o.correlation_of_lineup_predictions.toFixed(2)).join(' and ')}).`,
`Combinations of two big men are rare on the floor, so most of those cells are very uncertain, and the one listed rests on limited minutes.`,
`Coaches choose who plays together, so this shows what tends to happen, not what would happen if any two players were paired.`
].forEach(t=>byId('knowledge').append(el('li',t)));
</script></body></html>"""


def main():
    effects = pd.read_csv(REPORTS_FOLDER / "archetype_pair_effects.csv").query("side == 'offense'")
    checks = json.loads((REPORTS_FOLDER / "archetype_synergy_checks.json").read_text())
    position = {name: index for index, name in enumerate(checks["archetypes"])}
    duos = pd.concat([pd.read_csv(REPORTS_FOLDER / f"archetype_duo_predictions{suffix}.csv")
                      for suffix in ("_current_season", "")])
    data = {
        "checks": checks,
        "current": json.loads((REPORTS_FOLDER / "archetype_synergy_current_season.json").read_text()),
        "effects": [{"a": position[row.archetype_a], "b": position[row.archetype_b], "guess": round(row.best_guess, 3),
                     "raw": round(row.effect, 3), "error": round(row.standard_error, 3), "finding": bool(row.is_finding),
                     "seasons": int(row.seasons_with_same_sign)} for row in effects.itertuples()],
        "duos": duos[["season", "team", "player_a", "player_b", "shared_offensive_possessions",
                      "predicted_points_per_100", "uncertainty", "clearly_not_zero"]].round(2).values.tolist()}
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (REPORTS_FOLDER / "archetype_synergy_report.html").write_text(TEMPLATE.replace("__DATA__", text), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
