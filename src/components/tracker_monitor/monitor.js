/* Browser-owned clock: rendering packets never reruns the Streamlit app. */
const $ = id => document.getElementById(id);
const names = {CRASH:'Подтверждённое ДТП', NO_SIGNAL:'Связь потеряна', RESTORED:'Связь восстановлена',
  SPEEDING:'Превышение скорости', HARD_BRAKING:'Резкое торможение', HARD_ACCEL:'Резкое ускорение',
  SHARP_TURN:'Резкий поворот', NIGHT_DRIVING:'Ночная поездка', STOPPED:'Длительная остановка'};
let stream, receiver, cursor=0, nextIndex=0, playing=false, lastTick=0, replayStart=0;
let map, marker, lines, eventMarkers, known=[], outbox=[], sentRequest=null, lineCursor=0;
let segments=[], segment=null, currentLine=null, lastMapped=null;
const post = (type, extra={}) => parent.postMessage({isStreamlitMessage:true,type,...extra}, '*');
const height = () => post('streamlit:setFrameHeight', {height:document.documentElement.scrollHeight});
function sendNext() {
  if (sentRequest || !outbox.length) return;
  sentRequest=outbox[0]; post('streamlit:setComponentValue',{value:sentRequest, dataType:'json'});
}
function action(kind, event) {
  outbox.push({kind, trip_id:stream.trip_id, revision:stream.revision,
    received_indices:receiver.packets.map(p=>p.seq), cursor, incident_at:event?.incident_at,
    request_id:globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`});
  sendNext();
}
function pause() { playing=false; $('play').textContent='▶ Продолжить'; }
function process(fresh, notify=true) {
  for (const event of fresh) {
    if (['CRASH','NO_SIGNAL','RESTORED'].includes(event.type) && notify) action(event.type,event);
    if (['CRASH','NO_SIGNAL'].includes(event.type)) pause();
  }
}
function deliver(notify=true, stopAtIncident=false) {
  while (nextIndex < stream.samples.length && stream.samples[nextIndex].t <= cursor) {
    const packet=stream.samples[nextIndex++];
    if (!$('offline').checked) {
      const fresh=receiver.receive(packet);
      if(stopAtIncident&&fresh.some(e=>e.type==='CRASH')) {
        cursor=packet.t;process(fresh,notify);break;
      }
      process(fresh,notify);
    }
  }
  process(receiver.tick(cursor),notify);
}
function reset(target=0) {
  pause(); $('offline').checked=false; outbox=[]; sentRequest=null;
  receiver=new PacketReceiver(stream.limits); cursor=target;
  // A seek starts a new observed fragment, with 12 seconds of sensor context.
  replayStart=Math.max(0,target-12);
  nextIndex=stream.samples.findIndex(p=>p.t>=replayStart);
  if (nextIndex<0) nextIndex=stream.samples.length;
  resetMap(); deliver(); render(); fitMap();
}
function resetMap() {
  lines?.clearLayers(); eventMarkers?.clearLayers(); marker?.remove(); marker=null;
  lineCursor=0; segments=[]; segment=null; currentLine=null; lastMapped=null;
}
window.initTrackerMap=function() {
  if (map || !window.L) return;
  map=L.map('map',{attributionControl:true}).setView([55.75,37.62],12);
  map.attributionControl.setPrefix('<a href="https://leafletjs.com" target="_blank" rel="noopener">Leaflet</a>');
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{
    attribution:'&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a>',maxZoom:19
  }).addTo(map);
  lines=L.layerGroup().addTo(map); eventMarkers=L.layerGroup().addTo(map);
  updateMap(); fitMap();
};
window.trackerMapUnavailable=function() {
  $('map').textContent='Карта недоступна: библиотека не загрузилась. Координаты и приём пакетов работают.';
  $('map').classList.add('map-fallback');
};
function updateMap() {
  if (!map || !receiver?.packets.length) return;
  const packets=receiver.packets;
  for (;lineCursor<packets.length;lineCursor++) {
    const p=packets[lineCursor], point=[p.lat,p.lon];
    if (!lastMapped || p.t-lastMapped.t>1.01) {
      segment=[point]; segments.push(segment);
      currentLine=L.polyline(segment,{color:'#1761c5',weight:4}).addTo(lines);
    } else {segment.push(point);currentLine.addLatLng(point);}
    lastMapped=p;
  }
  const last=packets.at(-1), stale=cursor-last.t>=stream.limits.stale_after;
  const icon=L.divIcon({className:`car${stale?' stale':''}`,html:'🚘',iconSize:[36,36],iconAnchor:[18,18]});
  if (!marker) marker=L.marker([last.lat,last.lon],{icon}).addTo(map);
  else marker.setLatLng([last.lat,last.lon]).setIcon(icon);
  // Never fit to an unseen route. Keep the current received car in view.
  if (!map.getBounds().pad(-.15).contains(marker.getLatLng())) map.panTo(marker.getLatLng(),{animate:false});
  eventMarkers.clearLayers();
  for (const e of receiver.events.filter(e=>e.type==='CRASH')) {
    L.circleMarker([e.lat,e.lon],{color:'#d32f3d',fillOpacity:.8,radius:12}).addTo(eventMarkers)
      .bindTooltip(`${names.CRASH} · ${e.incident_at.slice(11)} · ${e.value.toFixed(1)} g`);
  }
}
function fitMap() { if(map&&receiver?.packets.length){map.invalidateSize();const p=receiver.packets.at(-1);map.setView([p.lat,p.lon],14,{animate:false});} }
function render() {
  if (!stream || !receiver.packets.length) return;
  const last=receiver.packets.at(-1), age=Math.max(0,cursor-last.t), stale=age>=stream.limits.stale_after;
  const crash=receiver.events.find(e=>e.type==='CRASH');
  const virtual=new Date(stream.origin.replace(' ','T')+'Z'); virtual.setUTCSeconds(virtual.getUTCSeconds()+Math.floor(cursor));
  $('clock').textContent=virtual.toISOString().slice(0,19).replace('T',' ')+' · МСК';
  $('phase').textContent=playing?'Приём пакетов · '+$('rate').value+'×':cursor>=stream.duration?'Запись завершена':'Часы эмулятора на паузе';
  $('seek').value=String(Math.floor(cursor));
  $('speed').textContent=last.speed_kmh.toFixed(1); $('speed-label').textContent=stale?'Последняя скорость · устарела':'Скорость';
  $('position').textContent=`${last.lat.toFixed(6)}, ${last.lon.toFixed(6)}`;
  $('packet-time').textContent=`Пакет ${last.timestamp.slice(11)} МСК`;
  $('impact').textContent=last.accel_z.toFixed(2);
  const expected=stream.samples.filter(p=>p.t>=replayStart&&p.t<=cursor).length;
  $('quality').textContent=`${receiver.packets.length} / ${expected}`;
  $('age').textContent=`Возраст пакета: ${age.toFixed(0)} с`;
  $('status').className='badge '+(age>=stream.limits.lost_after?'bad':stale?'warn':playing?'ok':'');
  $('status').textContent=age>=stream.limits.lost_after?'Нет связи':stale?'Данные устарели':playing?'Пакеты поступают':'Пауза · запись';
  const notice=$('notice'); notice.replaceChildren(); notice.className=crash?'crash':'';
  if(crash) {
    const saved=known.some(e=>e.type==='CRASH'&&e.incident_at===crash.incident_at);
    notice.append(document.createTextNode(`ДТП подтверждено: ${crash.incident_at.slice(11)} · ${crash.value.toFixed(1)} g. `+
      (saved?`Сигнал связан с FNOL-${stream.trip_id}.`:'Подтверждение передаётся в журнал…')));
    const open=document.createElement('button');open.textContent='Открыть дело FNOL';
    open.onclick=()=>{pause();action('OPEN_CASE',crash);render();};notice.append(document.createElement('br'),open);
  } else if (stale) notice.textContent='Положение и скорость относятся к последнему пакету. Потеря связи сама по себе не означает остановку или ДТП.';
  $('count').textContent=receiver.events.length;
  const timeline=$('timeline');timeline.replaceChildren();
  if(!receiver.events.length) {const p=document.createElement('p');p.className='footnote';p.textContent='Сигналов пока нет. Ожидаем принятые пакеты.';timeline.append(p);}
  for(const event of receiver.events.slice(-40).reverse()) {
    const node=document.createElement('div');node.className='signal '+event.type;
    const time=document.createElement('time');time.textContent=event.incident_at.slice(11);
    const title=document.createElement('b');title.textContent=names[event.type]||event.type;
    const text=document.createElement('p');text.textContent=event.text;
    node.append(time,title,text);timeline.append(node);
  }
  updateMap();height();
}
$('play').onclick=()=>{if(cursor>=stream.duration)reset();playing=!playing;lastTick=performance.now();$('play').textContent=playing?'Ⅱ Пауза':'▶ Продолжить';render();};
$('reset').onclick=()=>reset();$('bookmark').onclick=()=>reset(stream.incident_bookmark);
$('seek').onchange=event=>reset(Number(event.target.value));
$('offline').onchange=()=>{if(!$('offline').checked){
  // Recovery delivers only the latest packet, not a fictional catch-up history.
  const p=stream.samples[Math.max(0,nextIndex-1)];
  if(p&&p.seq>(receiver.packets.at(-1)?.seq??-1))process(receiver.receive(p));
}render();};
$('skip').onclick=()=>{cursor=Math.min(stream.duration,cursor+20);deliver(true,true);render();};
window.addEventListener('message', event=>{
  if(event.source!==parent || event.data.type!=='streamlit:render')return;
  const args=event.data.args;known=args.known||[];
  if(sentRequest&&args.ack===sentRequest.request_id){outbox.shift();sentRequest=null;sendNext();}
  if(!stream||stream.revision!==args.stream.revision){stream=args.stream;$('seek').max=stream.duration;
    $('client').textContent=args.client; $('context').textContent=args.context;
    $('bookmark').hidden=stream.incident_bookmark===null;reset();
  }else render();
});
setInterval(()=>{
  const now=performance.now(), elapsed=Math.min(1,(now-(lastTick||now))/1000);lastTick=now;
  if(!playing||!stream)return;
  // Hidden tabs do not run a background replay or register unseen incidents.
  if(document.hidden || (window.frameElement&&window.frameElement.getBoundingClientRect().width===0)){pause();render();return;}
  cursor=Math.min(stream.duration,cursor+elapsed*Number($('rate').value));deliver(true,true);
  if(cursor>=stream.duration)pause();render();
},150);
new ResizeObserver(()=>{map?.invalidateSize();height();}).observe(document.querySelector('main'));
post('streamlit:componentReady',{apiVersion:1});height();
