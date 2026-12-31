"""Builds reports/players_and_duos_report.html: every player's archetype percentages, one page per archetype, and the main duos.

Usage: python output/players_and_duos_report.py     (a second; run `python run_role_overlap.py together` first)

Player percentages come unchanged from ../nba_player_archetypes/reports/player_archetype_blends.csv.
"""
import ast
import json
from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parents[1]
REPORTS_FOLDER = PROJECT_FOLDER / "reports"
ARCHETYPES_FOLDER = PROJECT_FOLDER.parent / "nba_player_archetypes"
GROUPS = {"Shooters and perimeter defenders": ["Spot-up three-point shooter", "Corner shooter who defends scorers", "Guard who defends playmakers"],
          "Players who create their own shots": ["Pull-up shooting lead guard", "Mid-range shot creator", "Driving forward who draws fouls"],
          "Big men": ["Lob-dunking big man", "Three-point shooting big man", "Hook- and jump-shooting big man"]}

TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NBA players by archetype, and the main duos</title><style>
:root{color-scheme:light;--page:#fff;--ink:#191919;--mute:#666;--line:#e2e2e2;--soft:#f3f3f3;--one:#257de0;--heat:37,125,224}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#191919;--ink:#efefef;--mute:#9c9c9c;--line:#383838;--soft:#262626;--one:#338ced;--heat:51,140,237}}
*{box-sizing:border-box}body{background:var(--page);color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0}
main{max-width:1160px;margin:0 auto;padding:26px 16px 80px}h1{font-size:25px;line-height:1.25;margin:0 0 14px}p{margin:6px 0 10px;max-width:80ch}.quiet{color:var(--mute);font-size:14px}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 20px}nav a{padding:6px 11px;border:1px solid var(--line);border-radius:6px;color:var(--ink);text-decoration:none;font-size:14px}nav a:hover{background:var(--soft)}nav a[aria-current]{background:var(--ink);color:var(--page);border-color:var(--ink)}
h2{font-size:20px;margin:0 0 4px}.controls{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 8px}select,input{font:inherit;padding:7px 9px;background:var(--page);color:var(--ink);border:1px solid var(--mute);border-radius:6px;max-width:100%}input{width:210px}.numbers{display:flex;flex-wrap:wrap;align-items:center;gap:7px;margin-right:10px}.numbers input{width:84px}@media(max-width:600px){.numbers{margin-right:0}.numbers input{width:64px}}
.scroll{overflow-x:auto}table{border-collapse:separate;border-spacing:0;font-size:14px;width:100%}
th,td{padding:6px 8px;text-align:left;border-bottom:1px solid var(--line)}thead th{color:var(--mute);font-weight:500;font-size:13px;vertical-align:bottom;line-height:1.3}
.number{text-align:right;font-variant-numeric:tabular-nums}td.number{white-space:nowrap}th button{all:unset;cursor:pointer}th button:hover{color:var(--ink)}th button:focus-visible,nav a:focus-visible{outline:2px solid var(--one);outline-offset:2px}th[aria-sort] button{color:var(--ink);font-weight:650}
.name{position:sticky;left:0;background:var(--page);z-index:1}td.name{white-space:nowrap}#mix td.share{text-align:center;font-variant-numeric:tabular-nums;border-left:2px solid var(--page)}#mix th.share{text-align:center;width:84px;min-width:84px;font-size:12px}
#mix .group th{border-bottom:0;text-align:center;padding-bottom:0}.zero{color:var(--mute);opacity:.6}.bar{display:inline-block;height:12px;background:var(--one);border-radius:0 3px 3px 0;vertical-align:-1px;margin-right:8px;min-width:1px}
.break td{color:var(--mute);background:var(--soft);font-size:13px}.break td span{position:sticky;left:8px}.few{color:var(--mute)}.margin{color:var(--mute);font-size:13px}td.sorted{font-weight:650}
@media(max-width:620px){main{padding:18px 12px 60px}th,td{padding:6px 5px}.wide{display:none}td.name{white-space:normal;min-width:108px}.name{border-right:1px solid var(--line)}input{width:100%}#one .bar{display:none}nav{flex-wrap:nowrap;overflow-x:auto;padding:2px 0 8px}nav a{white-space:nowrap}}
</style></head><body><main><h1>NBA players by archetype, and the main duos</h1><nav id="tabs"></nav><h2 id="title"></h2><p id="about"></p><div id="more"></div>
<div class="controls" id="controls"></div><p class="quiet" id="count" aria-live="polite"></p><div class="scroll"><table id="mix"></table><table id="one"></table><table id="duo-list"></table></div></main><script>
const data=__DATA__,byId=id=>document.getElementById(id),names=data.names,seasons=data.seasons;
const [ID,SEASON,TEAM,TIME,MIX]=[0,1,2,3,4],plain=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase(),low=s=>s[0].toLowerCase()+s.slice(1),count=n=>n.toLocaleString('en-US');
const el=(tag,text,name)=>{const e=document.createElement(tag);if(text!=null)e.textContent=text;if(name)e.className=name;return e};
const signed=x=>{const t=Math.abs(x).toFixed(1);return t==='0.0'?t:(x>0?'+':'\u2212')+t},share=x=>x>0&&x<.005?'<1%':Math.round(100*x)+'%';
const pages=[['players','All players'],...names.map((n,i)=>['archetype-'+(i+1),n]),['duos','Duos']];
const state={page:'players',season:String(seasons.length-1),team:'',search:'',minutes:data.checks.fewest_minutes_of_main_duos,sort:{players:['time',-1],one:['share',-1],duos:['combined',-1]}};
pages.forEach(([k,t])=>{const a=el('a',t);a.href='#'+k;a.dataset.page=k;byId('tabs').append(a)});
// One season as published, or several averaged by possessions played.
function averaged(choice){const wanted=choice==='three'?seasons.length-3:choice==='all'?0:+choice,single=!isNaN(choice),found=new Map();
data.rows.forEach(r=>{if(single?r[SEASON]!==wanted:r[SEASON]<wanted)return;let p=found.get(r[ID]);if(!p){p={name:data.players[r[ID]],time:0,mix:names.map(()=>0),team:'',last:-1};found.set(r[ID],p)}
p.time+=r[TIME];r[MIX].forEach((v,i)=>p.mix[i]+=v/1e4*r[TIME]);if(r[SEASON]>p.last){p.last=r[SEASON];p.team=r[TEAM]}});
return [...found.values()].map(p=>({...p,mix:p.mix.map(v=>v/p.time),key:plain(p.name),enough:p.time>=data.fewest}))}
const averages={},listOf=c=>averages[c]??=averaged(c);
function control(tag,label,value,options,change){const c=el(tag);c.setAttribute('aria-label',label);if(options)options.forEach(([v,t])=>c.append(new Option(t,v)));else{c.type='search';c.placeholder=label}c.value=value;c.oninput=()=>change(c.value);byId('controls').append(c);return c}
function sortable(row,key,text,kind,name,first=-1){const th=el('th',null,name),b=el('button',text),[now,way]=state.sort[kind];if(now===key){th.setAttribute('aria-sort',way<0?'descending':'ascending');b.textContent+=way<0?' \u2193':' \u2191'}
b.onclick=()=>{state.sort[kind]=[key,now===key?-way:first];draw()};th.append(b);row.append(th)}
const words=()=>plain(state.search).split(/\s+/).filter(Boolean);
function ordered(list,kind,value){const [key,way]=state.sort[kind];return list.sort((a,b)=>{const x=value(a,key),y=value(b,key);return (b.enough!==false)-(a.enough!==false)||(typeof x==='string'?x.localeCompare(y):x-y)*way||b.time-a.time})}
function divide(body,columns){const r=el('tr',null,'break'),c=el('td');c.colSpan=columns;c.append(el('span',`Under ${data.fewest} possessions: too little playing time for a reliable mix, so always listed last`));r.append(c);body.append(r)}
function chosenPlayers(){return listOf(state.season).filter(p=>(!state.team||p.team===state.team)&&words().every(w=>p.key.includes(w)))}
function drawPlayers(){const t=byId('mix'),head=el('thead'),group=el('tr',null,'group'),row=el('tr');group.append(el('th',null,'name'),el('th'),el('th',null,'wide'));Object.entries(data.groups).forEach(([g,m])=>{const c=el('th',g);c.colSpan=m.length;group.append(c)});
sortable(row,'name','Player','players','name',1);sortable(row,'team','Team','players','',1);sortable(row,'time','Possessions','players','number wide');names.forEach((n,i)=>sortable(row,i,n,'players','share'));head.append(group,row);
const list=ordered(chosenPlayers(),'players',(p,k)=>typeof k==='number'?p.mix[k]:p[k]),body=el('tbody');let few=false;
list.forEach(p=>{if(!p.enough&&!few){few=true;divide(body,names.length+3)}const r=el('tr',null,p.enough?'':'few');r.append(el('td',p.name,'name'),el('td',p.team),el('td',count(p.time),'number wide'));
p.mix.forEach((v,i)=>{const c=el('td',share(v),'share'+(v<.005?' zero':''));if(v>=.005)c.style.background=`rgba(var(--heat),${(.06+.5*v).toFixed(2)})`;c.title=`${p.name}: ${share(v)} ${low(names[i])}`;r.append(c)});body.append(r)});t.replaceChildren(head,body);return list}
function drawOne(a){const t=byId('one'),head=el('thead'),row=el('tr');row.append(el('th','#','number'));sortable(row,'name','Player','one','name',1);sortable(row,'team','Team','one','',1);sortable(row,'share','Share','one','');sortable(row,'time','Possessions','one','number wide');row.append(el('th','Rest of the mix','wide'));head.append(row);
const list=ordered(chosenPlayers(),'one',(p,k)=>k==='share'?p.mix[a]:p[k]),body=el('tbody');let few=false;
list.forEach((p,i)=>{if(!p.enough&&!few){few=true;divide(body,6)}const r=el('tr',null,p.enough?'':'few'),c=el('td'),b=el('i',null,'bar');b.style.width=130*p.mix[a]+'px';c.style.whiteSpace='nowrap';c.append(b,share(p.mix[a]));
const rest=p.mix.map((v,j)=>[v,j]).filter(([v,j])=>j!==a&&v>=.05).sort((x,y)=>y[0]-x[0]).slice(0,3).map(([v,j])=>`${share(v)} ${low(names[j])}`).join(', ');
r.append(el('td',i+1,'number'),el('td',p.name,'name'),el('td',p.team),c,el('td',count(p.time),'number wide'),el('td',rest,'wide'));body.append(r)});t.replaceChildren(head,body);return list}
const duoColumns=[['combined','Combined rating'],['sum','Sum of their own ratings'],['actual','Difference'],['predicted','Predicted difference']];
const inside=(x,from,to)=>x>=(from??-Infinity)&&x<=(to??Infinity);
function drawDuos(){const t=byId('duo-list'),head=el('thead'),row=el('tr');sortable(row,'name','Duo','duos','name',1);sortable(row,'team','Team','duos','wide',1);sortable(row,'time','Minutes together','duos','number wide');duoColumns.forEach(([k,n])=>sortable(row,k,n,'duos','number'+(k==='sum'?' wide':'')));head.append(row);
const list=ordered(data.duos.filter(d=>d.time>=(state.minutes??0)&&inside(d.combined,state.combinedFrom,state.combinedTo)&&[d.ratingA,d.ratingB].every(r=>inside(r,state.ownFrom,state.ownTo))&&(!state.team||d.team===state.team)&&words().every(w=>d.key.includes(w))),'duos',(d,k)=>d[k]),body=el('tbody'),sorted=state.sort.duos[0];
list.forEach(d=>{const r=el('tr'),who=el('td',null,'name');who.append(d.a+' ',el('span',signed(d.ratingA),'margin'),' and '+d.b+' ',el('span',signed(d.ratingB),'margin'));r.append(who,el('td',d.team,'wide'));r.append(el('td',count(d.time),'number wide'));
duoColumns.forEach(([k])=>{const c=el('td',signed(d[k]),'number'+(k==='sum'?' wide':'')+(sorted===k?' sorted':''));if(k==='combined')c.append(el('span',` \u00b1${d.margin.toFixed(1)}`,'margin'));r.append(c)});body.append(r)});t.replaceChildren(head,body);return list}
data.duos=data.duos.map(([team,a,b,time,sum,combined,actual,predicted,margin,ratingA,ratingB])=>({a:data.players[a],b:data.players[b],ratingA,ratingB,team,time,sum,combined,actual,predicted,margin,name:`${data.players[a]} and ${data.players[b]}`,key:plain(data.players[a]+' '+data.players[b])}));
function draw(){const a=state.page.startsWith('archetype-')?+state.page.slice(10)-1:-1,list=state.page==='duos'?drawDuos():a>=0?drawOne(a):drawPlayers();
const few=state.page==='duos'?0:list.filter(p=>!p.enough).length;byId('count').textContent=list.length?`${count(list.length)} ${state.page==='duos'?'duo':'player'}${list.length===1?'':'s'}${few?`, ${count(few)} of them with too little playing time for a reliable mix`:''}. Select a column heading to sort; select it again to reverse.`:state.page==='duos'?'No duo matches. Try wider limits, another team or spelling.':'Nobody matches. Try another season, team or spelling.';
const order=byId('order');if(order)order.value=state.sort[a>=0?'one':'duos'].join()}
const seasonOptions=[...seasons.map((s,i)=>[String(i),s]).reverse()];
function show(){const page=location.hash.slice(1);state.page=pages.some(p=>p[0]===page)?page:'players';const duo=state.page==='duos',a=state.page.startsWith('archetype-')?+state.page.slice(10)-1:-1,i=pages.findIndex(p=>p[0]===state.page);
document.querySelectorAll('nav a').forEach(x=>{if(x.dataset.page===state.page){x.setAttribute('aria-current','page');x.parentNode.scrollLeft=x.offsetLeft-x.parentNode.offsetLeft-20}else x.removeAttribute('aria-current')});byId('mix').hidden=duo||a>=0;byId('one').hidden=a<0;byId('duo-list').hidden=!duo;
byId('title').textContent=duo?'The main duos':pages[i][1];const k=data.checks,more=byId('more');more.replaceChildren();
byId('about').textContent=duo?`How good today\u2019s duos are now. Every game since 2020-21 counts, but a game counts half as much for every ${k.seasons_until_a_game_counts_half} seasons that have passed since. The list has every duo with at least ${k.fewest_minutes_in_2025_26} minutes together in 2025-26. The minutes filter counts all minutes together since 2020-21 and starts at ${k.fewest_minutes_of_main_duos}; type a lower number to see more duos. For the ratings, a blank box means no limit. Ratings are points per 100 possessions, offense and defense together, compared with two average players and adjusted for teammates and opponents.`:a>=0?data.descriptions[names[a]]:'How much of each archetype every player is. Each row adds up to 100%, apart from rounding.';
if(duo){const ul=el('ul');ul.style.cssText='margin:0 0 10px;padding-left:20px;max-width:80ch';[['Combined rating','our best estimate of how good the two are together. The \u00b1 is its 95% margin.'],['Sum of their own ratings','the two small numbers beside the names, added up. A player has the same rating in every duo.'],['Difference',`combined rating minus that sum, after seeing how the two did together. Its margin is about \u00b1${k.difference.typical_95_percent_margin.toFixed(1)} for every duo, so hardly any single difference is certain (${k.difference.clearly_not_zero} of the ${count(k.main_duos)} with ${k.fewest_minutes_of_main_duos}+ minutes).`],['Predicted difference','what we expect from their playing styles alone. It only counts how much both are shot creators, the one effect that passed the test on other seasons. Above zero means less overlap than usual.']].forEach(([b,t])=>{const li=el('li');li.append(el('b',b+': '),t);ul.append(li)});more.append(ul,el('p',`Players and duos are estimated in one model, and results hold a lot of luck. So players are pulled toward what is usual for their playing time, and duos toward the prediction. For duos that leaves little: seeing them play typically moves the difference by only ${k.difference.typical_size_beyond_predicted.toFixed(1)} from the prediction. We checked the ratings on quarters of a season the model had not seen: ${Math.round(100*k.next_quarter['as used'].share_of_a_gap_that_shows_up)}% of a gap between two duos showed up again, against ${Math.round(100*k.next_quarter['duos hardly pulled'].share_of_a_gap_that_shows_up)}% when duos are hardly pulled.`,'quiet'))}
byId('controls').replaceChildren();
if(!duo)control('select','Season',state.season,[...seasonOptions,['three','Last three seasons, averaged'],['all','All six seasons, averaged']],v=>{state.season=v;draw()});
if(a>=0||duo){const kind=duo?'duos':'one',o=duo?duoColumns.flatMap(([k,n])=>[[k+',-1',n+': highest first'],[k+',1',n+': lowest first']]):[['share,-1','Highest share first'],['share,1','Lowest share first']];control('select','Order',state.sort[kind].join(),o,v=>{const [k,w]=v.split(',');state.sort[kind]=[k,+w];draw()}).id='order'}
control('select','Team',state.team,[['','All teams'],...data.teams.map(t=>[t,t])],v=>{state.team=v;draw()});control('input','Find a player',state.search,null,v=>{state.search=v;draw()});
if(duo){const number=(label,key,step)=>{const c=control('input',label,state[key]??'',null,v=>{state[key]=v===''?null:+v;draw()});c.type='number';c.step=step;c.placeholder='any';return c},
group=(...parts)=>{const g=el('span',null,'numbers');g.append(...parts);byId('controls').append(g)};
group('Minutes together: at least',number('Minimum minutes together','minutes',50));
group('Combined rating: from',number('Lowest combined rating','combinedFrom',.5),'to',number('Highest combined rating','combinedTo',.5));
group('Each player\u2019s rating: from',number('Lowest rating of either player','ownFrom',.5),'to',number('Highest rating of either player','ownTo',.5))}
draw()}
window.onhashchange=()=>{show();scrollTo(0,0)};show();
</script></body></html>"""


def archetype_descriptions():
    """The hand-written descriptions, read without running the other project."""
    source = (ARCHETYPES_FOLDER / "output" / "archetype_profiles_report.py").read_text(encoding="utf-8")
    return next(ast.literal_eval(node.value) for node in ast.parse(source).body
                if isinstance(node, ast.Assign) and node.targets[0].id == "DESCRIPTIONS")


def main():
    mixes = pd.read_csv(ARCHETYPES_FOLDER / "reports" / "player_archetype_blends.csv")
    names = [name for group in GROUPS.values() for name in group]
    if set(names) != set(mixes.columns[4:13]):
        raise ValueError("the archetypes changed; rewrite GROUPS")
    seasons = sorted(mixes.season.unique())
    teams = pd.concat([pd.read_parquet(PROJECT_FOLDER / "data" / "cache" / f"players_{season[:4]}.parquet", columns=["season", "player_id", "team"])
                       for season in seasons])
    teams = teams.set_index(["season", "player_id"]).team
    mixes["team"] = teams.reindex(pd.MultiIndex.from_arrays([mixes.season.str[:4].astype(int), mixes.player_id])).values
    if mixes[mixes.team.isna()].offensive_plus_defensive_possessions.max() > 50:
        raise ValueError("a player with real playing time has no team")
    mixes["team"] = mixes.team.fillna("")          # a few who played seconds and never touched a statistic
    players = mixes.drop_duplicates("player_id").reset_index(drop=True)
    index = pd.Series(players.index, index=players.player_id)
    rows = [[int(index[row.player_id]), seasons.index(row.season), row.team, int(row.offensive_plus_defensive_possessions), mix]
            for row, mix in zip(mixes.itertuples(), (mixes[names] * 1e4).round().astype(int).values.tolist())]
    duos = pd.read_csv(REPORTS_FOLDER / "duo_ratings.csv")
    # Totals are added up from the rounded parts, so that the shown numbers always fit together.
    ratings = duos[["rating_a", "rating_b"]].round(1)
    alone = ratings.sum(axis=1).round(1)
    total = (alone + duos.difference.round(1)).round(1)
    duo_rows = [[d.team, int(index[d.player_a_id]), int(index[d.player_b_id]), int(d.minutes_together),
                 s, c, d.difference, d.predicted_difference, round(1.96 * d.combined_rating_error, 1), a, b]
                for d, s, c, a, b in zip(duos.itertuples(), alone.tolist(), total.tolist(), ratings.rating_a.tolist(), ratings.rating_b.tolist())]
    report = {"names": names, "groups": GROUPS, "seasons": seasons, "teams": sorted(set(mixes.team) - {""}), "players": players.full_name.tolist(),
              "rows": rows, "duos": duo_rows, "descriptions": archetype_descriptions(),
              "fewest": int(mixes[mixes.used_to_find_archetypes].offensive_plus_defensive_possessions.min()),
              "checks": json.loads((REPORTS_FOLDER / "duo_ratings_checks.json").read_text(encoding="utf-8"))}
    text = json.dumps(report, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (REPORTS_FOLDER / "players_and_duos_report.html").write_text(TEMPLATE.replace("__DATA__", text), encoding="utf-8")


if __name__ == "__main__":
    main()
