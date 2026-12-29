"""Builds reports/archetype_profiles_report.html from reports/archetype_profiles.json.

Usage: python output/archetype_profiles_report.py     (a second; run export_archetype_profiles.py and
check_guarding_overlap.py first)

The descriptions and group names were written by hand, last, from the numbers. They are only words for the reader.
"""
import json
from pathlib import Path

REPORTS_FOLDER = Path(__file__).resolve().parents[1] / "reports"

DESCRIPTIONS = {
    "Spot-up three-point shooter": "Waits for the pass and shoots a three. Most of their shots are threes, few come off the dribble, and nearly all their baskets are assisted. They pass, rebound, steal and block little. On defense they are kept on other shooters.",
    "Corner shooter who defends scorers": "Takes few shots, mostly from the corner or at the rim, and stands out on defense. They guard the other team's lead guards and mid-range scorers far more often than chance would put them there, and get the most steals.",
    "Guard who defends playmakers": "A guard who runs some of the offense and guards the opposing ball handler. They pass a lot and create about half of their own baskets, but shoot far less than a lead guard. Whom they guard is a large part of what sets them apart.",
    "Lob-dunking big man": "Lives at the rim: dunks, lobs and putbacks, and practically no threes. They get the most offensive rebounds and blocks, and guard other big men. This is the clearest and steadiest of the nine.",
    "Pull-up shooting lead guard": "Has the ball and creates. They take the most shots, give the most assists and commit the most turnovers. Most of their threes come off the dribble, and few of their baskets are assisted. They tend to guard opponents who shoot little.",
    "Mid-range shot creator": "Shoots about as much as a lead guard, but mostly from between the rim and the arc: pull-ups, fadeaways and turnarounds. They pass less and need an assist a little more often than a lead guard, and guard a fairly mixed set of opponents.",
    "Three-point shooting big man": "Defends like a center and shoots like a spot-up shooter. They guard other big men and block shots, but more than half of their own shots are threes, almost never off the dribble.",
    "Driving forward who draws fouls": "Attacks the basket off the dribble. About half of their shots are at the rim, they draw many shooting fouls, and they shoot few threes. This is more an ingredient than a type: many players have some of it, but the pure version is really Zion Williamson.",
    "Hook- and jump-shooting big man": "A big man the offense runs through. They add hooks, short jumpers and post moves to shots at the rim, pass more than twice as much as the other two big men, and get the most defensive rebounds.",
}
GROUPS = [  # (members, name) of every group that later splits
    (["Lob-dunking big man", "Three-point shooting big man", "Hook- and jump-shooting big man"], "Big men"),
    (["Three-point shooting big man", "Hook- and jump-shooting big man"], "Big men who score away from the rim"),
    (["Spot-up three-point shooter", "Corner shooter who defends scorers", "Guard who defends playmakers", "Pull-up shooting lead guard",
      "Mid-range shot creator", "Driving forward who draws fouls"], "Guards, wings and forwards"),
    (["Pull-up shooting lead guard", "Mid-range shot creator", "Driving forward who draws fouls"], "Players who create their own shots"),
    (["Mid-range shot creator", "Driving forward who draws fouls"], "Creators who work inside the arc"),
    (["Spot-up three-point shooter", "Corner shooter who defends scorers", "Guard who defends playmakers"], "Shooters and perimeter defenders"),
    (["Corner shooter who defends scorers", "Guard who defends playmakers"], "Perimeter defenders"),
]

TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>The nine player archetypes</title><style>
:root{color-scheme:light;--page:#fff;--ink:#191919;--mute:#666;--line:#e2e2e2;--soft:#f6f6f6;--one:#257de0;--two:#f47230;--heat:37,125,224}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#191919;--ink:#efefef;--mute:#9c9c9c;--line:#383838;--soft:#242424;--one:#338ced;--two:#e76624;--heat:51,140,237}}
*{box-sizing:border-box}body{background:var(--page);color:var(--ink);font:16px/1.55 system-ui,sans-serif;margin:0}
main{max-width:820px;margin:0 auto;padding:36px 16px 80px}h1{font-size:27px;line-height:1.25;margin:0 0 12px}
h2{font-size:20px;margin:48px 0 6px}h3{font-size:17px;margin:30px 0 4px}p{margin:6px 0 12px;max-width:70ch}.quiet{color:var(--mute);font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;width:100%}
th,td{padding:7px 8px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--mute);font-weight:500}
.number{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}th.number{white-space:normal}ol,ul{padding-left:22px}li{margin:8px 0;max-width:72ch}
.tree,.tree ul{list-style:none;margin:0;padding:0}.tree ul{padding-left:20px;border-left:1px solid var(--line);margin-left:4px}.tree li{margin:0;padding:7px 0 0 0;max-width:none}
.tree .why{color:var(--mute);font-size:14px;display:block}.tree .leaf{font-weight:650}
.bar{display:grid;grid-template-columns:190px 1fr 44px;gap:10px;align-items:center;font-size:14px;margin:5px 0}.bar span:last-child{text-align:right;font-variant-numeric:tabular-nums}
.bar div{height:14px}.bar i{display:block;height:100%;background:var(--one);border-radius:0 4px 4px 0;min-width:1px}
.facts{margin:0 0 4px;padding:0;list-style:none;font-size:14px}.facts li{margin:3px 0;max-width:none}.facts b{font-weight:500;color:var(--mute)}
#grid{table-layout:fixed}#grid th{border:0;font-size:13px;padding:4px 6px 4px 0;vertical-align:middle}#grid thead th{text-align:center}#grid col.names{width:35%}
#grid td{text-align:center;vertical-align:middle;height:36px;padding:0;border:2px solid var(--page);font-size:13px;font-variant-numeric:tabular-nums;cursor:pointer}#grid td:focus-visible{outline:2px solid var(--ink);outline-offset:-3px}
.bar.two{grid-template-columns:190px 1fr 86px}.bar.two div{height:20px}.bar.two i{height:9px;margin-bottom:2px}.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;margin:4px 0 8px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
select{font:inherit;font-size:15px;padding:7px 9px;background:var(--page);color:var(--ink);border:1px solid var(--mute);border-radius:6px;margin:0 8px 10px 0;max-width:100%}
details{margin:12px 0}summary{cursor:pointer;color:var(--mute);font-size:14px}
@media(max-width:560px){th,td{padding:7px 5px}.bar{grid-template-columns:128px 1fr 40px}.bar.two{grid-template-columns:118px 1fr 80px}#grid .full{display:none}#grid col.names{width:26px}#grid td{height:32px;font-size:11px}}
@media(min-width:561px){#key{display:none}}#key{font-size:14px}
</style></head><body><main>
<h1>The nine archetypes are separated by how players get their shots and by whom they guard</h1>
<p id="summary"></p>
<h2>How they were found</h2>
<ol><li><b>Describe every player.</b> <span id="measures"></span></li>
<li><b>Measure the distance between every two players.</b> A measure counts for more if it is steady for the same player and differs between players. Below, 1.0 is the distance between two typical players. <span id="same"></span></li>
<li><b>Find the corners.</b> The method looks for nine extreme styles such that every player can be written as a mix of them. Those nine are the archetypes.</li>
<li><b>Mix.</b> Each player gets shares that add up to 100%. The names were added last, by hand.</li></ol>
<p>So an archetype is a corner that players lean toward, not a box they sit in. It says what a player does, never how well.</p>
<h2>How the nine split apart</h2>
<p>Ask the method for two groups, then three, and so on. Each step cuts one group in two, which gives a family tree. The number shows the order: early splits are the big differences, late ones the small ones.</p><p>The first four groups come out the same however defense is counted. After that the order shifts, and the percentages below, taken from the distance as used, would give defense less.</p>
<div id="tree"></div>
<h2>What the distance is made of</h2>
<p id="made-text"></p><div class="legend"><span><i style="background:var(--one)"></i>As used</span><span><i style="background:var(--two)"></i>With the defensive measures collapsed</span></div>
<div id="made"></div>
<h2>The nine, one by one</h2>
<p class="quiet" id="profile-note"></p>
<div id="profiles"></div>
<details><summary>All rates side by side</summary><div class="scroll"><table id="rates"></table></div></details>
<h2>How far apart they are</h2>
<p>Darker is further apart. 1.0 is two typical players. Select a cell to compare the two below.</p>
<table id="grid"></table><ol id="key"></ol>
<h2 id="compare-title">Compare any two</h2>
<div><select id="first" aria-label="First archetype"></select><select id="second" aria-label="Second archetype"></select></div>
<p id="compare-text"></p>
<div id="compare-made"></div>
<div class="scroll"><table id="compare-rates"></table></div>
<h2>How solid each one is</h2>
<p>How many different players are mostly this type; how often it came back nearly the same in 24 reruns that left out 30% of the players; how well a player's share carries over to next season; and how alike the type is when everything about whom players guard is taken away. For the last two, 1 is identical.</p>
<div class="scroll"><table id="solid"></table></div>
<ul id="solid-text"></ul>
<h2>What to keep in mind</h2><ul id="limits"></ul>
</main><script>
const report=__DATA__,byId=id=>document.getElementById(id),A=report.archetypes,names=A.map(a=>a.name);
const percent=x=>Math.round(100*x)+'%',list=x=>x.length<2?x.join(''):x.slice(0,-1).join(', ')+' and '+x[x.length-1],low=s=>s[0].toLowerCase()+s.slice(1);
const shareRates=['Threes off the dribble','Own baskets that were assisted'],show=(k,v)=>shareRates.includes(k)?percent(v):v.toFixed(1);
function el(tag,text,name){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(name)e.className=name;return e}
function row(parent,cells,tag='td',numeric=[]){const r=el('tr');cells.forEach((c,i)=>r.append(el(tag,c,numeric.includes(i)?'number':'')));parent.append(r);return r}
function bars(parent,parts){parent.replaceChildren();const top=Math.max(...Object.values(parts));Object.entries(parts).sort((a,b)=>b[1]-a[1]).forEach(([k,v])=>{const b=el('div',null,'bar'),track=el('div'),fill=el('i');fill.style.width=Math.max(0,v/top*100)+'%';track.append(fill);b.append(el('span',k),track,el('span',percent(Math.max(0,v))));b.title=`${k}: ${percent(Math.max(0,v))} of the distance`;parent.append(b)})}
const main2=(parts,n=2)=>Object.entries(parts).sort((a,b)=>b[1]-a[1]).slice(0,n).filter((p,i)=>!i||p[1]>=.1).map(([k,v])=>`${low(k)} (${percent(v)})`);
const pairOf=(a,b)=>report.pairs.find(p=>(p.a===a&&p.b===b)||(p.a===b&&p.b===a));
const count=report.player_seasons.toLocaleString('en-US');
byId('summary').textContent=`They come from ${count} player-seasons, 2020-21 to 2025-26, compared only on style. The first cut is big men against everyone else. The second is players who create their own shots against those who don't. The typical player mixes about three, and ${percent(report.mostly_one)} are more than half one of them.`;
byId('measures').textContent=`${report.measures} measures per season, all rates or shares: which shots from where, passes, rebounds, turnovers, fouls, steals, blocks, and whom they guard. Makes and misses, points, minutes and starting are left out.`;
byId('same').textContent=`The same player's odd and even games are ${report.same_player_odd_and_even_games.toFixed(2)} apart.`;
const same=(x,y)=>x.length===y.length&&x.every(v=>y.includes(v)),groupName=m=>m.length===1?names[m[0]]:(report.groups.find(g=>same(g.members,m))||{name:m.map(i=>names[i]).join(' / ')}).name;
function branch(members){const li=el('li'),split=report.splits.find(s=>same(s.whole,members));li.append(el('span',groupName(members),members.length===1?'leaf':''));
if(split){li.append(el('span',`Split ${split.number-1}: mostly by ${list(main2(split.made_of))}`,'why'));const ul=el('ul');split.parts.forEach(p=>ul.append(branch(p)));li.append(ul)}return li}
const root=el('ul',null,'tree'),all=names.map((_,i)=>i);report.groups.push({members:all,name:'All players'});root.append(branch(all));byId('tree').append(root);
const other=report.overlap.variants.find(v=>v.variant===report.overlap.main),joint=report.overlap.variants.filter(v=>v.variant.startsWith('joint')).map(v=>v.guarding_share_of_distance);
Object.entries(report.typical_distance_made_of).forEach(([k,v])=>{const b=el('div',null,'bar two'),track=el('div');[[v,'--one'],[other.distance_made_of[k],'--two']].forEach(([x,c])=>{const f=el('i');f.style.width=x/.5*100+'%';f.style.background=`var(${c})`;track.append(f)});b.append(el('span',k),track,el('span',`${percent(v)} / ${percent(other.distance_made_of[k])}`));b.title=`${k}: ${percent(v)} as used, ${percent(other.distance_made_of[k])} with the defensive measures collapsed`;byId('made').append(b)});
byId('made-text').textContent=`Shots and whom a player guards make up most of it, but how much belongs to defense depends on how it is counted. Whom a player guards is described by ${report.overlap.guarding_measures} measures that largely repeat each other, so as used it gets ${percent(report.typical_distance_made_of['Whom they guard'])}. Collapsed into the ${report.overlap.collapsed_into} combinations that hold most of their information, it gets ${percent(other.guarding_share_of_distance)}. Correcting for overlap in every measure gives ${percent(Math.min(...joint))} to ${percent(Math.max(...joint))}.`;
byId('profile-note').textContent=`Rates are per 100 possessions on the floor, for the ${report.clearest} player-seasons with the largest share of each archetype. In brackets: the league. Examples are regular players, with their share. "Guards more than usual" compares with the opponents on the floor at the time.`;
const wanted=[['Threes','Threes off the dribble','Own baskets that were assisted'],['Shots','Shots at the rim','Steals'],['Assists','Shots','Own baskets that were assisted'],['Shots at the rim','Offensive rebounds','Blocks'],['Shots','Assists','Threes off the dribble'],['Shots','Other two-point shots','Assists'],['Threes','Threes off the dribble','Blocks'],['Shots at the rim','Shooting fouls drawn','Threes'],['Other two-point shots','Assists','Defensive rebounds']];
A.forEach((a,i)=>{const box=el('section');box.append(el('h3',a.name),el('p',report.descriptions[a.name]));const near=all.filter(j=>j!==i).sort((x,y)=>pairOf(i,x).distance-pairOf(i,y).distance)[0],p=pairOf(i,near),facts=el('ul',null,'facts');
const fact=(k,v)=>{const li=el('li');li.append(el('b',k+' '),v);facts.append(li)};
fact('Players:',a.examples.slice(0,5).map(e=>`${e.player} ${percent(e.share)}`).join(', '));
fact('Numbers:',wanted[i].map(k=>`${low(k)} ${show(k,a.rates[k])} (${show(k,report.league_rates[k])})`).join(', '));
const guards=Object.entries(a.guards).sort((x,y)=>y[1]-x[1]).slice(0,2);fact('Guards more than usual:',guards.map(([k,v])=>`${low(k)} (${v.toFixed(1)}\u00d7)`).join(', '));
fact('Closest archetype:',`${low(names[near])}, ${p.distance.toFixed(2)} away. Told apart by ${list(main2(p.made_of,3))}.`);
if(p.in_between.length)fact('In between the two:',p.in_between.map(e=>e.player).join(', '));
fact('How common:',`${percent(a.average_share)} of an average player; ${a.players_mostly_this} player-seasons by ${report.different_players_mostly_this[a.name]} players are mostly this.`);box.append(facts);byId('profiles').append(box)});
const rateNames=Object.keys(report.league_rates);row(byId('rates'),['',...rateNames],'th',rateNames.map((_,i)=>i+1));[...A,{name:'League',rates:report.league_rates}].forEach(a=>row(byId('rates'),[a.name,...rateNames.map(k=>show(k,a.rates[k]))],'td',rateNames.map((_,i)=>i+1)));
const grid=byId('grid'),cols=el('colgroup');cols.append(el('col',null,'names'));names.forEach(()=>cols.append(el('col')));grid.append(cols);const head=el('thead'),hr=el('tr');hr.append(el('th'));names.forEach((n,i)=>{const h=el('th',i+1);h.title=n;hr.append(h)});head.append(hr);grid.append(head);
const far=Math.max(...report.pairs.map(p=>p.distance)),body=el('tbody');names.forEach((n,i)=>{const r=el('tr'),h=el('th',i+1);h.append(el('span','. '+n,'full'));r.append(h);names.forEach((m,j)=>{const c=el('td');if(i!==j){const d=pairOf(i,j).distance;c.textContent=d.toFixed(1);c.style.background=`rgba(var(--heat),${(.08+.5*(d-.7)/(far-.7)).toFixed(2)})`;c.tabIndex=0;c.title=`${n} and ${low(m)}: ${d.toFixed(2)}`;c.setAttribute('aria-label',c.title);const pick=()=>{byId('first').value=i;byId('second').value=j;compare();byId('compare-title').scrollIntoView({behavior:'smooth'})};c.onclick=pick;c.onkeydown=e=>{if(e.key==='Enter')pick()}}else c.style.cursor='default';r.append(c)});body.append(r)});grid.append(body);names.forEach(n=>byId('key').append(el('li',n)));
['first','second'].forEach((id,k)=>{names.forEach((n,i)=>byId(id).append(new Option(n,i)));byId(id).value=[1,2][k];byId(id).oninput=compare});
function compare(){const a=+byId('first').value,b=+byId('second').value,t=byId('compare-rates');t.replaceChildren();byId('compare-made').replaceChildren();if(a===b){byId('compare-text').textContent='Pick two different archetypes.';return}
const p=pairOf(a,b),flip=p.a!==a;byId('compare-text').textContent=`${p.distance.toFixed(2)} apart. What the distance between them is made of:`;bars(byId('compare-made'),p.made_of);
const between=p.in_between.length?`Regular players in between: ${p.in_between.map(e=>{const s=flip?[e.shares[1],e.shares[0]]:e.shares;return `${e.player}, ${percent(s[0])} and ${percent(s[1])}`}).join('; ')}.`:'No regular player has at least a quarter of both.';byId('compare-text').textContent=`${p.distance.toFixed(2)} apart. ${between} What the distance is made of:`;
row(t,['Per 100 possessions',names[a],names[b],'League'],'th',[1,2,3]);rateNames.forEach(k=>row(t,[k,show(k,A[a].rates[k]),show(k,A[b].rates[k]),show(k,report.league_rates[k])],'td',[1,2,3]))}
compare();
const without=report.changes_tested.find(c=>c.change.startsWith('no defensive')).match,others=report.changes_tested.filter(c=>!c.change.startsWith('no defensive')),worst=Math.min(...others.flatMap(c=>Object.values(c.match)));
row(byId('solid'),['Archetype','Different players mostly this','Came back in reruns','Next season','Without whom they guard'],'th',[1,2,3,4]);A.forEach(a=>row(byId('solid'),[a.name,report.different_players_mostly_this[a.name],percent(report.match_when_redrawn[a.name]['share_at_least_0.9']),report.next_season_correlation[a.name].toFixed(2),without[a.name].toFixed(2)],'td',[1,2,3,4]));
[`Firmest: the lob-dunking big man, the pull-up shooting lead guard and the mid-range shot creator. They came back in every rerun, and even without defensive data.`,
`Firm, but built on defensive data: the spot-up shooter, the corner shooter and the guard who defends playmakers. With offense alone, the lines between them move.`,
`Finer distinctions: the three-point shooting and the hook- and jump-shooting big man. They are the last to split, and about one rerun in eight does not keep them apart in the same way.`,
`Weakest: the driving forward who draws fouls. Only ${report.different_players_mostly_this['Driving forward who draws fouls']} players are ever mostly this, and Zion Williamson accounts for most of those seasons. Read it as "how much of this does the player have".`,
`All nine survive when the overlapping defensive measures are collapsed: each matches at ${Math.min(...other.match).toFixed(2)} or better, and players keep ${percent(other.average_share_of_the_mix_in_common)} of their mix. For ${percent(1-other.same_main_archetype)} of player-seasons the largest archetype changes.`,
`Other choices hardly matter: with other shot zones, other cut-offs for rare events or other players used to learn the distance, every archetype matches at ${worst.toFixed(2)} or better.`].forEach(x=>byId('solid-text').append(el('li',x)));
[`Nine is a judgement call. In reruns with redrawn players the rule picked nine about half the time, and seven or ten about a quarter each. Four broad roles are the steadiest summary.`,
`There are no gaps between types. Players spread out smoothly, so somebody sits on every border. The nine together account for ${percent(report.described_by_the_nine)} of the differences between players.`,
`Seasons are compared within themselves, so this cannot say whether a type is becoming more common.`,
`Whom a player guards is partly the coach's decision. It describes the job they were given.`,
`Style changes: about ${percent(1-report.blend_kept_next_season)} of a typical player's mix moves from one season to the next.`].forEach(x=>byId('limits').append(el('li',x)));
</script></body></html>"""


def main():
    data = json.loads((REPORTS_FOLDER / "archetype_profiles.json").read_text(encoding="utf-8"))
    names = [archetype["name"] for archetype in data["archetypes"]]
    if set(names) != set(DESCRIPTIONS):
        raise ValueError("the archetypes changed; rewrite DESCRIPTIONS and GROUPS from the new numbers")
    data["descriptions"] = DESCRIPTIONS
    data["overlap"] = json.loads((REPORTS_FOLDER / "guarding_overlap_check.json").read_text(encoding="utf-8"))
    data["overlap"]["collapsed_into"] = int(data["overlap"]["main"].split()[-1])
    data["groups"] = [{"members": [names.index(member) for member in members], "name": name} for members, name in GROUPS]
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (REPORTS_FOLDER / "archetype_profiles_report.html").write_text(TEMPLATE.replace("__DATA__", text), encoding="utf-8")


if __name__ == "__main__":
    main()
