const $ = id => document.getElementById(id);
let canvas = $('canvas'), ctx, compositor;
const stage = $('stage');
const clone = value => JSON.parse(JSON.stringify(value));
const add = (a,b) => a.map((v,i) => v+b[i]);
const sub = (a,b) => a.map((v,i) => v-b[i]);
const mul = (a,k) => a.map(v => v*k);
const dot = (a,b) => a.reduce((v,x,i) => v+x*b[i],0);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm = a => mul(a,1/Math.hypot(...a));
const rotate = (v,axis,angle) => add(add(mul(v,Math.cos(angle)),mul(cross(axis,v),Math.sin(angle))),mul(axis,dot(axis,v)*(1-Math.cos(angle))));
let ws, meta, pose, epoch=0, seq=0, frame=0, playing=false, playBase=0, playAt=0;
let playbackSpeed=1;
let dirty=false, lastSend=0, heartbeat, pointer, displayed=-1;
let finishPaint=null, reconnectOnVisible=false;
const gizmoCanvas = $('gizmo-canvas');
const gizmoCtx = gizmoCanvas ? gizmoCanvas.getContext('2d') : null;
const maskBox = { enabled: false, mode: 'mask', bounds: [-0.7, -0.1, -0.7, 0.7, 1.9, 0.7], autoFitted: false, hoverHandle: -1, drag: null };
const sent = new Map(), diagnostics = {frames:[], errors:[], connected:false};
window.viewerDiagnostics = diagnostics;
function fallbackCanvas(){
  const replacement=canvas.cloneNode(false);canvas.replaceWith(replacement);canvas=replacement;
  compositor=null;ctx=canvas.getContext('2d',{alpha:false});diagnostics.compositor='server';
}
try {
  const {GridCompositor}=await import('./compositor.js?v=cas-1');
  compositor=new GridCompositor(canvas,{sharpen:new URLSearchParams(location.search).get('sharpen')!=='0'});diagnostics.compositor='webgl2';
  const graphicsCanvas=canvas;
  canvas.addEventListener('webglcontextlost',event=>{
    if(canvas!==graphicsCanvas)return;
    event.preventDefault();fallbackCanvas();ws?.close();
    overlay('Display interrupted','Reconnect to continue with server rendering.',true);
  });
} catch(error){fallbackCanvas();diagnostics.graphicsFallback=String(error);}

diagnostics.capture=()=>{compositor?.redraw();return canvas.toDataURL('image/png');};
function overlay(title, message, retry=false) {
  $('overlay').hidden=false;
  $('overlay').querySelector('h2').textContent=title;
  $('overlay').querySelector('p').textContent=message;
  $('overlay').querySelector('.spinner').hidden=retry;
  $('reconnect').hidden=!retry;
}
function status(text) { stage.setAttribute('aria-busy',String(text==='Connecting')); }
function timecode(seconds) {return `${Math.floor(seconds/60)}:${String(Math.floor(seconds%60)).padStart(2,'0')}`;}
function updateTimeline() {
  $('timeline').value=frame;
  $('timeline').style.setProperty('--progress',`${frame/Math.max(1,meta.frames-1)*100}%`);
  $('timeline').setAttribute('aria-valuetext',`Frame ${frame+1} of ${meta.frames}, ${(frame/meta.fps).toFixed(2)} seconds`);
  $('time').textContent=timecode(frame/meta.fps);
}
function drawMaskBoxGizmo() {
  if (!gizmoCanvas || !gizmoCtx) return;
  const w = Math.max(1, Math.round(stage.clientWidth));
  const h = Math.max(1, Math.round(stage.clientHeight));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (gizmoCanvas.width !== Math.round(w * dpr) || gizmoCanvas.height !== Math.round(h * dpr)) {
    gizmoCanvas.width = Math.round(w * dpr);
    gizmoCanvas.height = Math.round(h * dpr);
  }
  gizmoCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  gizmoCtx.clearRect(0, 0, w, h);
  if (!maskBox.enabled || !pose) return;
  const [x0, y0, z0, x1, y1, z1] = maskBox.bounds;
  const fwd = norm(sub(pose.target, pose.position));
  const right = norm(cross(fwd, norm(pose.up)));
  const down = cross(fwd, right);
  const focal = h / (2 * Math.tan((pose.fov * Math.PI / 180) / 2));
  const project = pt => {
    const d = sub(pt, pose.position);
    const cz = dot(d, fwd);
    if (cz <= 0.02) return null;
    const cx = dot(d, right);
    const cy = dot(d, down);
    return { x: w / 2 + focal * (cx / cz), y: h / 2 + focal * (cy / cz), z: cz };
  };
  const corners = [
    [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
    [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
  ].map(project);
  const edges = [
    [0,1],[1,2],[2,3],[3,0],
    [4,5],[5,6],[6,7],[7,4],
    [0,4],[1,5],[2,6],[3,7],
  ];
  gizmoCtx.save();
  gizmoCtx.strokeStyle = maskBox.mode === 'focus' ? 'rgba(250, 204, 21, 0.95)' : 'rgba(64, 165, 235, 0.9)';
  gizmoCtx.lineWidth = 1.6;
  gizmoCtx.setLineDash([5, 4]);
  gizmoCtx.beginPath();
  for (const [a, b] of edges) {
    const pa = corners[a], pb = corners[b];
    if (!pa || !pb) continue;
    gizmoCtx.moveTo(pa.x, pa.y);
    gizmoCtx.lineTo(pb.x, pb.y);
  }
  gizmoCtx.stroke();
  gizmoCtx.setLineDash([]);
  const cx = (x0 + x1) * 0.5, cy = (y0 + y1) * 0.5, cz = (z0 + z1) * 0.5;
  const handles = [
    { idx: 0, pos: [x0, cy, cz], axis: [1, 0, 0], color: '#ef4444', label: `X- ${x0.toFixed(2)}` },
    { idx: 3, pos: [x1, cy, cz], axis: [1, 0, 0], color: '#ef4444', label: `X+ ${x1.toFixed(2)}` },
    { idx: 1, pos: [cx, y0, cz], axis: [0, 1, 0], color: '#22c55e', label: `Y- ${y0.toFixed(2)}` },
    { idx: 4, pos: [cx, y1, cz], axis: [0, 1, 0], color: '#22c55e', label: `Y+ ${y1.toFixed(2)}` },
    { idx: 2, pos: [cx, cy, z0], axis: [0, 0, 1], color: '#3b82f6', label: `Z- ${z0.toFixed(2)}` },
    { idx: 5, pos: [cx, cy, z1], axis: [0, 0, 1], color: '#3b82f6', label: `Z+ ${z1.toFixed(2)}` },
    { idx: -1, pos: [cx, cy, cz], axis: [0, 0, 0], color: '#facc15', label: 'Move' },
  ];
  maskBox.screenHandles = [];
  for (let i = 0; i < handles.length; i++) {
    const item = handles[i];
    const p2 = project(item.pos);
    if (!p2) continue;
    const active = maskBox.hoverHandle === i || maskBox.drag?.handleIndex === i;
    if (item.idx >= 0) {
      const tip = project(add(item.pos, mul(item.axis, item.idx >= 3 ? 0.35 : -0.35)));
      if (tip) {
        gizmoCtx.strokeStyle = item.color;
        gizmoCtx.lineWidth = active ? 3.5 : 2.2;
        gizmoCtx.beginPath();
        gizmoCtx.moveTo(p2.x, p2.y);
        gizmoCtx.lineTo(tip.x, tip.y);
        gizmoCtx.stroke();
      }
      if (active) {
        const lineA = project(add(item.pos, mul(item.axis, -2.0)));
        const lineB = project(add(item.pos, mul(item.axis, 2.0)));
        if (lineA && lineB) {
          gizmoCtx.strokeStyle = item.color;
          gizmoCtx.globalAlpha = 0.45;
          gizmoCtx.lineWidth = 1.5;
          gizmoCtx.beginPath();
          gizmoCtx.moveTo(lineA.x, lineA.y);
          gizmoCtx.lineTo(lineB.x, lineB.y);
          gizmoCtx.stroke();
          gizmoCtx.globalAlpha = 1;
        }
      }
    }
    if (active) {
      gizmoCtx.fillStyle = 'rgba(255, 255, 255, 0.22)';
      gizmoCtx.beginPath();
      gizmoCtx.arc(p2.x, p2.y, 14, 0, Math.PI * 2);
      gizmoCtx.fill();
    }
    gizmoCtx.fillStyle = item.color;
    gizmoCtx.strokeStyle = '#ffffff';
    gizmoCtx.lineWidth = active ? 2.5 : 1.8;
    gizmoCtx.beginPath();
    gizmoCtx.arc(p2.x, p2.y, active ? 9.5 : 7.5, 0, Math.PI * 2);
    gizmoCtx.fill();
    gizmoCtx.stroke();
    if (active || item.idx >= 0) {
      gizmoCtx.font = active ? '700 12px Lato, Arial, sans-serif' : '600 11px Lato, Arial, sans-serif';
      gizmoCtx.fillStyle = '#ffffff';
      gizmoCtx.fillText(item.label, p2.x + 11, p2.y - 8);
    }
    maskBox.screenHandles.push({ i, boundIdx: item.idx, pos: item.pos, axis: item.axis, x: p2.x, y: p2.y, z: p2.z });
  }
  gizmoCtx.restore();
}
function hitMaskBoxHandle(clientX, clientY) {
  if (!maskBox.enabled || !maskBox.screenHandles) return null;
  const rect = stage.getBoundingClientRect();
  const lx = clientX - rect.left, ly = clientY - rect.top;
  let best = null, bestDist = 26;
  for (const h of maskBox.screenHandles) {
    const dist = Math.hypot(lx - h.x, ly - h.y);
    if (dist < bestDist) { bestDist = dist; best = h; }
  }
  return best;
}
window.addEventListener('message', event => {
  const msg = event.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'mask_box_sync') {
    const wasEnabled = maskBox.enabled;
    maskBox.enabled = !!msg.enabled;
    maskBox.mode = msg.mode === 'focus' ? 'focus' : 'mask';
    if (Array.isArray(msg.bounds) && msg.bounds.length === 6) {
      maskBox.bounds = msg.bounds.map(v => Number(v) || 0);
    }
    if (!wasEnabled && maskBox.enabled && !maskBox.autoFitted && Array.isArray(meta?.subject_bounds) && meta.subject_bounds.length === 6) {
      maskBox.autoFitted = true;
      maskBox.bounds = meta.subject_bounds.map(Number);
      if (window.parent && window.parent !== window) {
        window.parent.postMessage({ type: 'mask_box_update', bounds: [...maskBox.bounds] }, '*');
      }
    }
    drawMaskBoxGizmo();
  }
});
function request() {
  if (!meta || ws?.readyState!==WebSocket.OPEN) return;
  dirty=true;
}
function changed() {drawMaskBoxGizmo();request();}
function defaultCamera() {
  const camera=clone(meta.camera);

  camera.position=add(camera.target,mul(sub(camera.position,camera.target),2));
  return camera;
}
function setPlaying(value) {
  playing=value && !!meta && ws?.readyState===WebSocket.OPEN;
  playBase=frame; playAt=performance.now();
  $('play').classList.toggle('playing',playing);
  $('play').setAttribute('aria-label',playing?'Pause':'Play');
  request();
}
function seek(value,discrete=true) {
  if(!meta) return;
  frame=Math.max(0,Math.min(meta.frames-1,Math.round(Number(value)||0)));
  if(discrete)epoch++; playBase=frame; playAt=performance.now(); updateTimeline(); changed();
}
function sendView(now) {
  const id=++seq;
  const payload={type:'view',seq:id,epoch,frame,camera:pose,quality:'final',background:$('background').value,layers:!!compositor,
    viewport:{width:Math.max(1,Math.round(stage.clientWidth)),height:Math.max(1,Math.round(stage.clientHeight))}};
  sent.set(id,now); while(sent.size>500) sent.delete(sent.keys().next().value);
  ws.send(JSON.stringify(payload)); dirty=false; lastSend=now;
}
function tick(now) {
  if(meta && playing) {
    const current=(playBase+Math.floor((now-playAt)*meta.fps*playbackSpeed/1000))%meta.frames;
    if(current!==frame) {frame=current;updateTimeline();request();}
  }
  if(dirty && ws?.readyState===WebSocket.OPEN && now-lastSend>=1000/(meta?.max_fps||30)-1) sendView(now);
  requestAnimationFrame(tick);
}
async function present(buffer, socket) {
  const length=new DataView(buffer).getUint32(0);
  const header=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,length)));
  const layered=header.transport==='rgb-alpha-v1', offset=4+length;
  if(layered && (!Number.isSafeInteger(header.color_bytes)||!Number.isSafeInteger(header.alpha_bytes)||header.color_bytes<=0||header.alpha_bytes<=0||offset+header.color_bytes+header.alpha_bytes!==buffer.byteLength))throw Error('Invalid frame layers');
  const blob=new Blob([buffer.slice(offset,layered?offset+header.color_bytes:buffer.byteLength)],{type:header.quality==='lossless'?'image/png':'image/jpeg'});
  if(socket!==ws) return;
  if(!document.hidden && header.epoch===epoch && header.seq>displayed) {
    const started=performance.now(),options={premultiplyAlpha:'none',colorSpaceConversion:'none',imageOrientation:'none'};
    const blobs=[blob];
    if(layered)blobs.push(new Blob([buffer.slice(offset+header.color_bytes)],{type:'image/png'}));
    const decoded=await Promise.allSettled(blobs.map(blob=>createImageBitmap(blob,options)));
    const failed=decoded.find(item=>item.status==='rejected');
    if(failed){for(const item of decoded)if(item.status==='fulfilled')item.value.close();throw failed.reason;}
    const [bitmap,alpha]=decoded.map(item=>item.value), decode_ms=performance.now()-started;
    try {

      if(socket===ws && header.epoch===epoch && header.seq>displayed) {
        if(compositor)compositor.draw(bitmap,alpha,header);
        else {
          if(layered)throw Error('Graphics context unavailable');
          if(canvas.width!==bitmap.width || canvas.height!==bitmap.height){canvas.width=bitmap.width;canvas.height=bitmap.height;}
          ctx.drawImage(bitmap,0,0);
        }
        displayed=header.seq;
        $('overlay').hidden=true;
        await new Promise(resolve=>{
          const done=()=>{cancelAnimationFrame(token);finishPaint=null;resolve();};
          const token=requestAnimationFrame(done);finishPaint=done;
          if(document.hidden)done();
        });
        const now=performance.now(), elapsed=now-(sent.get(header.seq)??now);
        diagnostics.frames.push({...header,presentedAt:now,latency_ms:elapsed,decode_ms,payload_bytes:buffer.byteLength});
        if(diagnostics.frames.length>1000) diagnostics.frames.shift();

      }
    } finally {bitmap.close();alpha?.close();}
  }
  for(const key of sent.keys()) if(key<=header.seq) sent.delete(key);
  if(socket===ws && socket.readyState===WebSocket.OPEN) socket.send(JSON.stringify({type:'ack',seq:header.seq}));
}
function updateLiveBadge() {
  const badge = $('live-badge');
  if (!badge || !meta) return;
  if (!meta.live && !meta.step) { badge.hidden = true; return; }
  badge.hidden = false;
  const pts = Number(meta.points || 0).toLocaleString('en-US');
  const step = Number(meta.step || 0).toLocaleString('en-US');
  badge.textContent = meta.live ? `Live · Step ${step} · ${pts} Gaussians` : `Step ${step} · ${pts} Gaussians`;
}
function connect() {
  if(ws && ws.readyState<2) ws.close();
  meta=null; dirty=false; displayed=-1; sent.clear(); epoch++;
  clearInterval(heartbeat); overlay('Opening your scene','Preparing the first frame…'); status('Connecting');
  const url=new URL('ws',location.href);url.protocol=location.protocol==='https:'?'wss:':'ws:';
  const socket=new WebSocket(url); ws=socket;
  socket.binaryType='arraybuffer';
  socket.onmessage=async event=>{
    if(socket!==ws) return;
    try {
      if(typeof event.data!=='string') {await present(event.data,socket);return;}
      const message=JSON.parse(event.data);
      if(message.type==='hello') {
        meta=message;pose=defaultCamera();frame=0;seq=0;
        document.title=`${meta.title} · 4DAnyone`;
        $('duration').textContent=timecode(meta.frames/meta.fps);
        $('timeline').max=meta.frames-1;
        updateLiveBadge();
        diagnostics.connected=true;reconnectOnVisible=true;diagnostics.metadata=meta;status('Connected',true);updateTimeline();drawMaskBoxGizmo();request();
        heartbeat=setInterval(()=>{if(socket.readyState===WebSocket.OPEN)socket.send(JSON.stringify({type:'ping'}));},5000);
      } else if(message.type==='live_status') {
        if(meta){meta.step=message.step;meta.points=message.points;updateLiveBadge();request();}
      } else if(message.type==='busy' || message.type==='error') {
        if(message.type==='busy')reconnectOnVisible=false;
        diagnostics.errors.push(message);overlay(message.type==='busy'?'Viewer in use':'Connection interrupted',message.message,true);
      }
    } catch(error) {
      if(socket!==ws)return;
      if(typeof event.data!=='string' && compositor){fallbackCanvas();diagnostics.graphicsFallback=String(error);}
      diagnostics.errors.push(String(error));overlay('Could not display this frame','Reconnect to reload the scene.',true);socket.close();
    }
  };
  socket.onclose=()=>{
    if(socket!==ws)return;
    clearInterval(heartbeat);setPlaying(false);dirty=false;
    diagnostics.connected=false;status('Disconnected');
    if($('overlay').hidden || $('reconnect').hidden) overlay('Connection closed','Reconnect to continue exploring the scene.',true);
  };
  socket.onerror=()=>status('Connection error');
}
$('reconnect').onclick=connect;
$('play').onclick=()=>setPlaying(!playing);
$('timeline').oninput=event=>seek(event.target.value,false);
$('timeline').onchange=event=>seek(event.target.value,false);
const choiceMenus=[];
function setupChoiceMenu(id,onSelect){
  const button=$(id),menu=$(`${id}-menu`),control=$(`${id}-control`);
  const options=[...menu.querySelectorAll('[data-value]')];
  const close=(restoreFocus=false)=>{
    menu.hidden=true;button.setAttribute('aria-expanded','false');
    if(restoreFocus)button.focus();
  };
  const open=(index=options.findIndex(option=>option.dataset.value===button.value))=>{
    choiceMenus.forEach(other=>other.close());$('help-menu').open=false;
    menu.hidden=false;button.setAttribute('aria-expanded','true');
    options[index].focus({preventScroll:true});
  };
  button.onclick=()=>menu.hidden?open():close();
  button.onkeydown=event=>{
    if(event.key==='ArrowDown'||event.key==='ArrowUp'){
      event.preventDefault();open(event.key==='ArrowDown'?0:options.length-1);
    }
  };
  options.forEach(option=>option.onclick=()=>{
    button.value=option.dataset.value;
    $(`${id}-label`).textContent=option.textContent;
    button.setAttribute('aria-label',`${menu.getAttribute('aria-label')}: ${option.textContent}`);
    options.forEach(item=>item.setAttribute('aria-checked',String(item===option)));
    onSelect(button.value);close(true);
  });
  menu.onkeydown=event=>{
    const index=options.indexOf(document.activeElement);
    let next;
    if(event.key==='ArrowDown')next=(index+1)%options.length;
    if(event.key==='ArrowUp')next=(index-1+options.length)%options.length;
    if(event.key==='Home')next=0;
    if(event.key==='End')next=options.length-1;
    if(next!==undefined){event.preventDefault();options[next].focus();}
    if(event.key==='Escape'){event.preventDefault();close(true);}
    if(event.key==='Tab'){

      button.focus();close();
    }
  };
  control.addEventListener('focusout',event=>{
    if(!control.contains(event.relatedTarget))close();
  });
  choiceMenus.push({control,close});
}
setupChoiceMenu('speed',value=>{
  playbackSpeed=Number(value);playBase=frame;playAt=performance.now();
});
setupChoiceMenu('background',value=>{
  $('background').querySelector('.background-swatch').style.background={black:'#000',gray:'#808080',white:'#fff'}[value];
  epoch++;changed();
});
function resetCamera(){if(meta){pose=defaultCamera();epoch++;changed();}}
function zoom(amount) {
  if(!pose)return;
  const offset=sub(pose.position,pose.target), distance=Math.hypot(...offset);
  const original=Math.hypot(...sub(meta.camera.position,meta.camera.target));
  const next=Math.max(original*.08,Math.min(original*15,distance*Math.exp(amount)));
  pose.position=add(pose.target,mul(offset,next/distance));changed();
}
stage.oncontextmenu=event=>event.preventDefault();
stage.onpointerdown=event=>{
  if(!pose || pointer || event.target.closest('button,a'))return;
  const hit = hitMaskBoxHandle(event.clientX, event.clientY);
  if (hit && event.button === 0) {
    stage.focus({preventScroll:true});
    const h = Math.max(1, Math.round(stage.clientHeight));
    const w = Math.max(1, Math.round(stage.clientWidth));
    const fwd = norm(sub(pose.target, pose.position));
    const right = norm(cross(fwd, norm(pose.up)));
    const down = cross(fwd, right);
    const focal = h / (2 * Math.tan((pose.fov * Math.PI / 180) / 2));
    const proj = pt => {
      const d = sub(pt, pose.position);
      const cz = dot(d, fwd);
      if (cz <= 0.02) return null;
      return [w / 2 + focal * (dot(d, right) / cz), h / 2 + focal * (dot(d, down) / cz)];
    };
    const p0 = proj(hit.pos);
    const p1 = proj(add(hit.pos, hit.axis));
    let dir2 = [1, 0, 0];
    if (hit.boundIdx >= 0 && p0 && p1) {
      const vx = p1[0] - p0[0], vy = p1[1] - p0[1];
      const len = Math.hypot(vx, vy);
      if (len > 1e-4) dir2 = [vx / len, vy / len, len];
    }
    const camScale = hit.z / focal;
    maskBox.drag = {
      id: event.pointerId,
      handleIndex: hit.i,
      boundIdx: hit.boundIdx,
      startX: event.clientX,
      startY: event.clientY,
      startBounds: [...maskBox.bounds],
      right,
      down,
      camScale,
      dir2,
      worldPerPx: dir2[2] ? Math.min(camScale * 3.0, 1 / dir2[2]) : camScale,
    };
    stage.setPointerCapture(event.pointerId);
    drawMaskBoxGizmo();
    return;
  }
  stage.focus({preventScroll:true});pointer={id:event.pointerId,x:event.clientX,y:event.clientY,pan:event.button===2||event.shiftKey};
  stage.setPointerCapture(event.pointerId);
};
stage.onpointermove=event=>{
  if (maskBox.drag && maskBox.drag.id === event.pointerId) {
    const totalDx = event.clientX - maskBox.drag.startX;
    const totalDy = event.clientY - maskBox.drag.startY;
    const bi = maskBox.drag.boundIdx;
    if (bi < 0) {
      const shift = add(
        mul(maskBox.drag.right, totalDx * maskBox.drag.camScale),
        mul(maskBox.drag.down, totalDy * maskBox.drag.camScale)
      );
      const sb = maskBox.drag.startBounds;
      maskBox.bounds = [
        Math.round((sb[0] + shift[0]) * 100) / 100,
        Math.round((sb[1] + shift[1]) * 100) / 100,
        Math.round((sb[2] + shift[2]) * 100) / 100,
        Math.round((sb[3] + shift[0]) * 100) / 100,
        Math.round((sb[4] + shift[1]) * 100) / 100,
        Math.round((sb[5] + shift[2]) * 100) / 100,
      ];
    } else {
      const projPx = totalDx * maskBox.drag.dir2[0] + totalDy * maskBox.drag.dir2[1];
      const delta = projPx * maskBox.drag.worldPerPx;
      const next = Math.round((maskBox.drag.startBounds[bi] + delta) * 100) / 100;
      if (bi < 3) maskBox.bounds[bi] = Math.min(next, maskBox.bounds[bi + 3] - 0.1);
      else maskBox.bounds[bi] = Math.max(next, maskBox.bounds[bi - 3] + 0.1);
    }
    drawMaskBoxGizmo();
    if (window.parent && window.parent !== window) {
      window.parent.postMessage({ type: 'mask_box_update', bounds: [...maskBox.bounds] }, '*');
    }
    return;
  }
  if (!pointer && maskBox.enabled) {
    const hit = hitMaskBoxHandle(event.clientX, event.clientY);
    const nextHover = hit ? hit.i : -1;
    if (nextHover !== maskBox.hoverHandle) {
      maskBox.hoverHandle = nextHover;
      stage.style.cursor = nextHover >= 0 ? 'pointer' : '';
      drawMaskBoxGizmo();
    }
  }
  if(!pointer || pointer.id!==event.pointerId)return;
  const dx=event.clientX-pointer.x,dy=event.clientY-pointer.y;pointer.x=event.clientX;pointer.y=event.clientY;
  let offset=sub(pose.position,pose.target), up=norm(pose.up), right=norm(cross(mul(offset,-1),up));
  if(pointer.pan || event.shiftKey) {
    const scale=2*Math.hypot(...offset)*Math.tan(pose.fov*Math.PI/360)/(meta.render_mode==='viewport'?stage.clientHeight:Math.min(stage.clientHeight,stage.clientWidth*meta.render_height/meta.render_width));
    const shift=add(mul(right,-dx*scale),mul(norm(cross(right,mul(offset,-1))),dy*scale));
    pose.position=add(pose.position,shift);pose.target=add(pose.target,shift);
  } else {
    offset=rotate(offset,up,-dx*.006);right=norm(cross(mul(offset,-1),up));
    const candidate=rotate(offset,right,-dy*.006);
    if(Math.abs(dot(norm(candidate),up))<.995)offset=candidate;
    pose.position=add(pose.target,offset);
  }
  changed();
};
function release(event){
  if(maskBox.drag?.id===event.pointerId){maskBox.drag=null;drawMaskBoxGizmo();}
  if(pointer?.id===event.pointerId){pointer=null;}
}
stage.onpointerup=release;stage.onpointercancel=release;stage.onlostpointercapture=release;
stage.addEventListener('wheel',event=>{event.preventDefault();zoom(Math.max(-.4,Math.min(.4,event.deltaY*.001)));},{passive:false});
function saveScreenshot() {
  if (!meta) return;
  const dataUrl = diagnostics.capture();
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = `4danyone-frame-${String(frame).padStart(4, '0')}.png`;
  link.click();
}
$('screenshot').onclick = saveScreenshot;
document.addEventListener('keydown',event=>{
  if(event.target.closest('input,select,button,summary') || !meta)return;
  if(event.code==='Space'){event.preventDefault();setPlaying(!playing);}
  if(event.code==='ArrowLeft'){event.preventDefault();setPlaying(false);seek(frame-1,!event.repeat);}
  if(event.code==='KeyR' && !event.ctrlKey && !event.metaKey && !event.altKey){event.preventDefault();resetCamera();}
  if(event.code==='KeyS' && !event.ctrlKey && !event.metaKey && !event.altKey){event.preventDefault();saveScreenshot();}
  if(event.code==='ArrowRight'){event.preventDefault();setPlaying(false);seek(frame+1,!event.repeat);}
});
document.addEventListener('pointerdown',event=>{
  if(!event.target.closest('#help-menu'))$('help-menu').open=false;
  choiceMenus.forEach(menu=>{if(!menu.control.contains(event.target))menu.close();});
});
document.addEventListener('keydown',event=>{
  if(event.key==='Escape' && $('help-menu').open){
    $('help-menu').open=false;$('help-menu').querySelector('summary').focus();
  }
});
$('help-menu').addEventListener('toggle',()=>{
  if($('help-menu').open)choiceMenus.forEach(menu=>menu.close());
});
document.addEventListener('visibilitychange',()=>{
  if(document.hidden){setPlaying(false);finishPaint?.();}
  else if(ws?.readyState===WebSocket.CLOSED && reconnectOnVisible)connect();
  else request();
});

new ResizeObserver(()=>{if(meta){drawMaskBoxGizmo();request();}}).observe(stage);
requestAnimationFrame(tick);connect();
