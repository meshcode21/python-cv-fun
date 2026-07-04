"""
🦾 IRON MAN — Holographic Interface (Performance Edition)
==========================================================
GESTURES:
  🖐  Open Hand   → Auto-spin hologram
  ✊  Fist        → Grab & move / charge repulsor
  ☝️  Point       → Laser pointer
  ✌️  Peace       → Hand height = zoom
  🤙  Pinch       → Manual rotate
  👍  Thumbs Up   → Next mode
  🖖  Three       → Explode view (Suit mode)

MODES:  M key or Thumbs Up cycles them
  1. Arc Reactor   2. Globe   3. Suit   4. Repulsor   5. Nanotech

KEYS:  M=mode  R=reset  S=screenshot  Q=quit

PERFORMANCE OPTIMISATIONS vs original:
  • Camera at 640x480 (not 1280x720) = 4x fewer pixels
  • Glow replaced with single thick+thin line  (no addWeighted loops)
  • draw_panel uses sub-region blend, no full img.copy()
  • Globe geometry pre-baked (sin/cos computed once)
  • Nanotech particles cut from 120 to 60
  • MediaPipe model_complexity=0  (fastest model)
  • dt capped so lag spikes dont spin the hologram wildly
"""

import cv2
import mediapipe as mp
import numpy as np
import time, math, os

# ── MediaPipe ────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles
TIPS = [4, 8, 12, 16, 20]

def finger_states(lm, hand):
    up = [lm[4].x < lm[3].x if hand=="Right" else lm[4].x > lm[3].x]
    for t in TIPS[1:]:
        up.append(lm[t].y < lm[t-2].y)
    return up

def detect_gesture(s):
    t,i,m,r,p = s
    if all(s):                                    return "OPEN"
    if not any(s):                                return "FIST"
    if i and not m and not r and not p:           return "POINT"
    if i and m and not r and not p:               return "PEACE"
    if t and not i and not m and not r and not p: return "THUMBSUP"
    if t and i and not m and not r and not p:     return "PINCH"
    if i and m and r and not p:                   return "THREE"
    return "MISC"

# ── Colours ──────────────────────────────────────────────
CYAN  = (255, 220,  60)
GOLD  = ( 30, 165, 255)
RED   = ( 40,  40, 220)
GREEN = ( 80, 220,  80)
WHITE = (255, 255, 255)
DIM   = ( 60, 120, 140)
BLACK = (  0,   0,   0)

# ── Fast primitives  (NO addWeighted loops) ───────────────
def fast_line(img, p1, p2, color, thick=1):
    """Cheap glow: one wide dim line + one bright core line."""
    dim = (color[0]//4, color[1]//4, color[2]//4)
    cv2.line(img, p1, p2, dim, thick+4)
    cv2.line(img, p1, p2, color, thick)

def fast_circle(img, center, radius, color, thick=1):
    dim = (color[0]//4, color[1]//4, color[2]//4)
    cv2.circle(img, center, radius+3, dim, max(1,thick+2) if thick>0 else -1)
    cv2.circle(img, center, radius, color, thick)

def fast_text(img, text, pos, scale, color, thick=1):
    pos = (int(pos[0]), int(pos[1]))
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, scale, BLACK, thick+3)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_DUPLEX, scale, color, thick)

def fast_panel(img, x1, y1, x2, y2, color=(5,15,20)):
    """Blend only the sub-region — no full-frame copy."""
    x1,y1,x2,y2 = max(0,x1),max(0,y1),min(img.shape[1],x2),min(img.shape[0],y2)
    if x2<=x1 or y2<=y1: return
    sub = img[y1:y2, x1:x2]
    dark = np.full_like(sub, color, dtype=np.uint8)
    cv2.addWeighted(dark, 0.78, sub, 0.22, 0, sub)
    img[y1:y2, x1:x2] = sub
    cv2.rectangle(img, (x1,y1), (x2,y2), CYAN, 1)

# ── 3-D projection ───────────────────────────────────────
def project(x, y, z, cx, cy, rx, ry):
    x2 =  x*math.cos(ry) - z*math.sin(ry)
    z2 =  x*math.sin(ry) + z*math.cos(ry)
    y3 =  y*math.cos(rx) - z2*math.sin(rx)
    z3 =  y*math.sin(rx) + z2*math.cos(rx)
    fov = 500
    dz  = fov / (fov + z3 + 300)
    return int(cx + x2*dz), int(cy + y3*dz), dz

def draw_edges(img, verts, edges, cx, cy, rx, ry, color, thick=1):
    proj = [project(x,y,z,cx,cy,rx,ry) for x,y,z in verts]
    for a,b in edges:
        p1,p2 = proj[a], proj[b]
        bright = int(70 + 185*p1[2])
        c = tuple(min(255, int(cc*bright/255)) for cc in color)
        fast_line(img, (p1[0],p1[1]), (p2[0],p2[1]), c, thick)

# ── Pre-bake globe geometry (computed once at startup) ────
def bake_globe(R=100, lat_n=7, lon_n=10, segs=30):
    lines = []
    for i in range(1, lat_n):
        lat=math.pi*i/lat_n - math.pi/2; r2=math.cos(lat)*R; y0=math.sin(lat)*R
        lines.append([(r2*math.cos(2*math.pi*s/segs), y0,
                       r2*math.sin(2*math.pi*s/segs)) for s in range(segs+1)])
    for j in range(lon_n):
        lon=2*math.pi*j/lon_n
        lines.append([(math.cos(math.pi*s/segs-math.pi/2)*math.cos(lon)*R,
                       math.sin(math.pi*s/segs-math.pi/2)*R,
                       math.cos(math.pi*s/segs-math.pi/2)*math.sin(lon)*R)
                      for s in range(segs+1)])
    eq = [(R*math.cos(2*math.pi*s/segs), 0,
           R*math.sin(2*math.pi*s/segs)) for s in range(segs+1)]
    return lines, eq

GLOBE_LINES, GLOBE_EQ = bake_globe()

def render_globe(img, cx, cy, ry, rx):
    for pts in GLOBE_LINES:
        prev=None
        for x,y,z in pts:
            p=project(x,y,z,cx,cy,rx,ry)
            if prev and p[2]>0 and prev[2]>0:
                fast_line(img,(prev[0],prev[1]),(p[0],p[1]),CYAN,1)
            prev=p
    prev=None
    for x,y,z in GLOBE_EQ:
        p=project(x,y,z,cx,cy,rx,ry)
        if prev and p[2]>0 and prev[2]>0:
            fast_line(img,(prev[0],prev[1]),(p[0],p[1]),GOLD,2)
        prev=p
    fast_text(img,"EARTH — LIVE SCAN",(cx-75,cy+115),0.42,CYAN)

# ── Arc Reactor ──────────────────────────────────────────
_SEG  = 44
_RING_A  = [2*math.pi*s/_SEG for s in range(_SEG+1)]
_SPOKE_A = [2*math.pi*s/9    for s in range(9)]

def render_arc_reactor(img, cx, cy, t, scale):
    R   = int(scale)
    for ri,rf in enumerate([0.22,0.40,0.60,0.82,1.0]):
        r     = int(R*rf)
        phase = t*(1.3-ri*0.18)*(1 if ri%2==0 else -1)
        pts   = [(cx+int(r*math.cos(a+phase)), cy+int(r*math.sin(a+phase)))
                 for a in _RING_A]
        for s in range(_SEG):
            fast_line(img,pts[s],pts[s+1],CYAN,1)
    sp = t*0.4
    for a in _SPOKE_A:
        aa=a+sp
        fast_line(img,
            (cx+int(R*0.22*math.cos(aa)), cy+int(R*0.22*math.sin(aa))),
            (cx+int(R*0.80*math.cos(aa)), cy+int(R*0.80*math.sin(aa))),
            DIM, 1)
    for j in range(3):
        a1=2*math.pi*j/3+t*0.5; a2=2*math.pi*(j+1)/3+t*0.5; r2=int(R*0.42)
        fast_line(img,
            (cx+int(r2*math.cos(a1)),cy+int(r2*math.sin(a1))),
            (cx+int(r2*math.cos(a2)),cy+int(r2*math.sin(a2))),GOLD,2)
    fast_circle(img,(cx,cy),int(R*0.17),CYAN,-1)
    fast_circle(img,(cx,cy),int(R*0.22),WHITE,1)
    fast_text(img,"ARC REACTOR v4.2",(cx-82,cy+R+20),0.42,CYAN)

# ── Suit ─────────────────────────────────────────────────
CUBE_V = [(-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),
          ( 1,-1,-1),( 1,-1,1),( 1,1,-1),( 1,1,1)]
CUBE_E = [(0,1),(1,3),(3,2),(2,0),(4,5),(5,7),(7,6),(6,4),
          (0,4),(1,5),(2,6),(3,7)]

def scale_verts(verts,sx,sy,sz,ox=0,oy=0,oz=0):
    return [(x*sx+ox,y*sy+oy,z*sz+oz) for x,y,z in verts]

def render_suit(img, cx, cy, ry, scale, explode=False):
    ef=1.35 if explode else 1.0; rx=0.25
    draw_edges(img,scale_verts(CUBE_V,scale*.30,scale*.33,scale*.28,0,-scale*.50*ef,0),
               CUBE_E,cx,cy,rx,ry,GOLD,2)
    draw_edges(img,scale_verts(CUBE_V,scale*.48,scale*.38,scale*.33,0,scale*.06,0),
               CUBE_E,cx,cy,rx,ry,CYAN,2)
    for sign in (-1,1):
        draw_edges(img,scale_verts(CUBE_V,scale*.18,scale*.34,scale*.18,
                   sign*scale*.70*ef,scale*.06,0),CUBE_E,cx,cy,rx,ry,GOLD,1)
    for sign in (-1,1):
        draw_edges(img,scale_verts(CUBE_V,scale*.20,scale*.50,scale*.20,
                   sign*scale*.24*ef,scale*.80*ef,0),CUBE_E,cx,cy,rx,ry,RED,1)
    p=project(0,scale*.06,scale*.33,cx,cy,rx,ry)
    fast_circle(img,(p[0],p[1]),int(scale*.09),CYAN,-1)
    fast_text(img,"MARK L — NANO SUIT",(cx-85,cy+int(scale)+20),0.42,GOLD)

# ── Repulsor ─────────────────────────────────────────────
def render_repulsor(img, cx, cy, t, scale, charging):
    charge=(math.sin(t*3)+1)/2 if charging else 0.3
    for i in range(5):
        r=int(scale*(i+1)/5*(0.5+0.5*charge))
        fast_circle(img,(cx,cy),r,CYAN,2)
    for b in range(6):
        a=2*math.pi*b/6+t*2
        r1=int(scale*0.10); r2=int(scale*(0.4+0.5*charge))
        fast_line(img,(cx+int(r1*math.cos(a)),cy+int(r1*math.sin(a))),
                      (cx+int(r2*math.cos(a)),cy+int(r2*math.sin(a))),GOLD,2)
    fast_circle(img,(cx,cy),int(scale*0.11),WHITE,-1)
    pct=int(charge*100)
    fast_text(img,f"REPULSOR {pct}%",(cx-65,cy+int(scale)+20),0.45,
              RED if pct<50 else (GOLD if pct<80 else CYAN))

# ── Nanotech ─────────────────────────────────────────────
_TARGETS = [(0,-.55),(0,-.36),(-.19,.02),(.19,.02),(-.27,.28),(.27,.28),
            (-.13,.55),(.13,.55),(0,.10),(-.46,.02),(.46,.02),
            (-.36,-.26),(.36,-.26),(-.09,-.50),(.09,-.50)]
NANO_N = 60

def init_particles():
    return [[float(np.random.randint(-170,170)),
             float(np.random.randint(-170,170)),
             float(np.random.randint(-170,170)),
             float(np.random.uniform(0.4,1.3))] for _ in range(NANO_N)]

def render_nanotech(img, cx, cy, ry, scale, particles):
    for idx,p in enumerate(particles):
        tx,ty=_TARGETS[idx%len(_TARGETS)]
        tx*=scale; ty*=scale
        spd=p[3]*0.05
        p[0]+=(tx-p[0])*spd; p[1]+=(ty-p[1])*spd; p[2]+=(-p[2])*spd
        pp=project(p[0],p[1],p[2],cx,cy,0.15,ry)
        r=max(1,int(3*pp[2]))
        b=int(90*pp[2]+80)
        cv2.circle(img,(pp[0],pp[1]),r,(min(255,b+50),min(255,b+70),min(255,b)),-1)
    fast_text(img,"NANOTECH — ASSEMBLING",(cx-96,cy+int(scale)+20),0.42,CYAN)

# ── Radar ────────────────────────────────────────────────
def draw_radar(img, bx, by, r, t, blips):
    cv2.circle(img,(bx,by),r,DIM,1)
    cv2.circle(img,(bx,by),r//2,DIM,1)
    cv2.line(img,(bx,by-r),(bx,by+r),DIM,1)
    cv2.line(img,(bx-r,by),(bx+r,by),DIM,1)
    a=t*1.5
    fast_line(img,(bx,by),(bx+int(r*math.cos(a)),by+int(r*math.sin(a))),GREEN,2)
    now=time.time()
    for bpx,bpy,ba,_ in blips:
        age=now-ba
        if 0<age<2:
            al=max(0,1-age/2)
            cv2.circle(img,(bx+bpx,by+bpy),3,
                       (int(GREEN[0]*al),int(GREEN[1]*al),int(GREEN[2]*al)),-1)

def draw_status_bars(img, x, y, bw, items):
    BH=11; GAP=5
    for i,(label,val,color) in enumerate(items):
        yy=y+i*(BH+GAP)
        cv2.rectangle(img,(x,yy),(x+bw,yy+BH),(15,25,30),-1)
        cv2.rectangle(img,(x,yy),(x+int(val*bw),yy+BH),color,-1)
        cv2.rectangle(img,(x,yy),(x+bw,yy+BH),DIM,1)
        cv2.putText(img,f"{label}:{int(val*100)}%",(x+3,yy+BH-2),
                    cv2.FONT_HERSHEY_PLAIN,0.72,WHITE,1)

def draw_brackets(img, cx, cy, sz):
    L=28; T=2
    for bx,by,dx,dy in [(cx-sz,cy-sz,1,1),(cx+sz,cy-sz,-1,1),
                         (cx-sz,cy+sz,1,-1),(cx+sz,cy+sz,-1,-1)]:
        cv2.line(img,(bx,by),(bx+dx*L,by),CYAN,T)
        cv2.line(img,(bx,by),(bx,by+dy*L),CYAN,T)

# ════════════════════════════════════════════════════════
MODES = ["ARC REACTOR","GLOBE","SUIT","REPULSOR","NANOTECH"]

def main():
    cap=cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)   # ⚡ 640x480
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print("❌ Camera not found."); return

    ret,frame=cap.read()
    h,w=frame.shape[:2]
    cx0,cy0=w//2,h//2

    holo_cx,holo_cy=cx0,cy0
    holo_scale=90.0
    rot_y=0.0; rot_x=0.25
    auto_spin=True; mode_idx=0
    explode=False; charging=False
    prev_gesture=""; thumb_cd=0
    save_count=0
    particles=init_particles()
    blips=[]; last_blip=0
    prev_time=time.time()

    JARVIS=["REPULSOR ARRAY READY","STRUCTURAL INTEGRITY: 100%",
            "THREAT LEVEL: MINIMAL","NANO-FLUID: OPTIMAL","SYSTEMS: ONLINE"]

    # ⚡ model_complexity=0 = fastest MediaPipe model
    hands=mp_hands.Hands(model_complexity=0, max_num_hands=1,
                         min_detection_confidence=0.70,
                         min_tracking_confidence=0.60)

    print("🦾 JARVIS online — Performance Mode")
    print("   M=mode  R=reset  S=screenshot  Q=quit")

    while True:
        ret,frame=cap.read()
        if not ret: break
        frame=cv2.flip(frame,1)

        # ⚡ Darken in-place (no copy)
        np.multiply(frame, 0.45, out=frame, casting="unsafe")
        frame=frame.astype(np.uint8)

        now=time.time()
        dt=min(now-prev_time, 0.05)   # cap dt at 50ms
        prev_time=now
        t=now

        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        results=hands.process(rgb)

        gesture="NONE"; hand_cx,hand_cy=-1,-1; index_x,index_y=-1,-1

        if results.multi_hand_landmarks:
            for lms,info in zip(results.multi_hand_landmarks,
                                results.multi_handedness):
                label=info.classification[0].label
                lm=lms.landmark
                states=finger_states(lm,label)
                gesture=detect_gesture(states)

                palm=lm[9]
                hand_cx=int(palm.x*w); hand_cy=int(palm.y*h)
                tip=lm[8]
                index_x=int(tip.x*w); index_y=int(tip.y*h)

                mp_drawing.draw_landmarks(frame,lms,mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style())

                if   gesture=="OPEN":    auto_spin=True
                elif gesture=="FIST":
                    auto_spin=False; holo_cx,holo_cy=hand_cx,hand_cy; charging=True
                elif gesture=="PEACE":
                    holo_scale=60+(1.0-hand_cy/h)*170
                elif gesture=="PINCH":
                    auto_spin=False
                    rot_y+=(index_x-hand_cx)*dt*0.04
                    rot_x+=(index_y-hand_cy)*dt*0.04
                elif gesture=="POINT":
                    cv2.line(frame,(index_x,index_y),(holo_cx,holo_cy),RED,2)
                    cv2.circle(frame,(index_x,index_y),6,RED,-1)
                elif gesture=="THREE" and gesture!=prev_gesture:
                    explode=not explode
                elif gesture=="THUMBSUP" and gesture!=prev_gesture:
                    if now-thumb_cd>1.0:
                        mode_idx=(mode_idx+1)%len(MODES); thumb_cd=now; charging=False

                if gesture!="FIST": charging=False

                if now-last_blip>1.0:
                    blips.append([np.random.randint(-50,50),
                                  np.random.randint(-50,50),now,0])
                    last_blip=now
                    if len(blips)>5: blips.pop(0)

                prev_gesture=gesture
        else:
            charging=False; prev_gesture="NONE"

        if auto_spin: rot_y+=dt*0.7

        # ── Render ───────────────────────────────────────
        mode=MODES[mode_idx]; sc=holo_scale
        if   mode=="ARC REACTOR": render_arc_reactor(frame,holo_cx,holo_cy,t,sc)
        elif mode=="GLOBE":        render_globe(frame,holo_cx,holo_cy,rot_y,rot_x)
        elif mode=="SUIT":         render_suit(frame,holo_cx,holo_cy,rot_y,sc*0.75,explode)
        elif mode=="REPULSOR":     render_repulsor(frame,holo_cx,holo_cy,t,sc,charging)
        elif mode=="NANOTECH":     render_nanotech(frame,holo_cx,holo_cy,rot_y,sc,particles)

        draw_brackets(frame,holo_cx,holo_cy,int(sc*1.05))

        sy=int(holo_cy+45*math.sin(t*1.2))
        cv2.line(frame,(0,sy),(w,sy),(CYAN[0]//6,CYAN[1]//6,CYAN[2]//6),1)

        # Top bar
        fast_panel(frame,0,0,w,36)
        fast_text(frame,"STARK INDUSTRIES — HOLOGRAPHIC HUD",(w//2-168,26),0.50,CYAN)
        fps=1/max(dt,1e-6)
        fast_text(frame,f"FPS:{fps:.0f}",(w-64,26),0.48,
                  GREEN if fps>20 else (GOLD if fps>12 else RED))

        # Mode pill
        fast_panel(frame,w//2-76,40,w//2+76,60)
        fast_text(frame,f"| {mode} |",(w//2-58,56),0.42,GOLD)

        # Gesture
        fast_panel(frame,4,40,165,60)
        gc={"OPEN":GREEN,"FIST":RED,"PEACE":CYAN,"THUMBSUP":GOLD,
            "POINT":RED,"PINCH":CYAN,"THREE":(200,0,200)}.get(gesture,DIM)
        fast_text(frame,f"GESTURE: {gesture}",(8,56),0.38,gc)

        # Radar
        rr=48
        fast_panel(frame,4,h-rr*2-14,rr*2+12,h-4)
        draw_radar(frame,rr+8,h-rr-8,rr,t,blips)

        # Status bars
        bw=148
        fast_panel(frame,w-bw-8,h-84,w-4,h-4)
        draw_status_bars(frame,w-bw-2,h-80,bw-4,[
            ("PWR", min(1,.55+(math.sin(t*.7)+1)/4),CYAN),
            ("SHLD",0.82,GREEN),("WPN",0.95,RED),("AI",1.0,GOLD)])

        # JARVIS ticker + legend
        fast_panel(frame,0,h-34,w,h-2)
        fast_text(frame,JARVIS[int(t*.35)%len(JARVIS)],(8,h-20),0.34,DIM)
        fast_text(frame,"👍Mode 🖐Spin ✊Grab ✌Zoom ☝Laser 🤙Rotate | M R S Q",
                  (w//2-200,h-6),0.33,DIM)

        cv2.imshow("🦾 IRON MAN — Holographic Interface",frame)

        key=cv2.waitKey(1)&0xFF
        if   key==ord('q'): break
        elif key==ord('m'): mode_idx=(mode_idx+1)%len(MODES)
        elif key==ord('r'):
            holo_cx,holo_cy=cx0,cy0; rot_y=0; rot_x=0.25; holo_scale=90; auto_spin=True
        elif key==ord('s'):
            fname=os.path.expanduser(f"~/Desktop/ironman_{save_count:03d}.png")
            cv2.imwrite(fname,frame); save_count+=1; print(f"📸 Saved {fname}")

    cap.release(); cv2.destroyAllWindows(); hands.close()
    print("🦾 JARVIS offline.")

if __name__=="__main__":
    main()