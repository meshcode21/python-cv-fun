"""
🐉 DRAGON FACE — Face-tracked fire breathing & red eyes
========================================================
FEATURES:
  🔥 Open mouth  → Dragon fire breathes from your mouth
  👁️ Eyes        → Glow red automatically (always on)
  😤 Nose        → Smoke particles drift upward
  💀 Skull mode  → Press S to toggle skull overlay
  ⚡ Lightning   → Press L for lightning from eyes
  🌑 Dark aura   → Vignette + dark surround always on
  💨 Smoke trail → Smoke wisps rise from nostrils always
  🎭 Horns       → Dragon horns drawn on forehead
  👑 Press 1-4   → Switch overlay modes:
        1 = Dragon (default)
        2 = Demon
        3 = Skull
        4 = Cyber

KEYS:
  1-4  → Mode
  L    → Lightning eyes toggle
  Q    → Quit
  S    → Screenshot

PERFORMANCE:
  • 640x480 camera
  • MediaPipe FaceMesh model_complexity=0
  • Particles pooled & pre-allocated
"""

import cv2
import mediapipe as mp
import numpy as np
import math, time, os, random

# ── MediaPipe ────────────────────────────────────────────
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

# Key landmark indices
# Lips
UPPER_LIP   = 13
LOWER_LIP   = 14
MOUTH_LEFT  = 61
MOUTH_RIGHT = 291
# Eyes
LEFT_EYE_TOP    = 159
LEFT_EYE_BOT    = 145
LEFT_EYE_CENTER = 468   # iris (refine_landmarks=True)
RIGHT_EYE_TOP   = 386
RIGHT_EYE_BOT   = 374
RIGHT_EYE_CENTER= 473
# Nose
NOSE_TIP  = 1
NOSE_L    = 129
NOSE_R    = 358
# Forehead
FOREHEAD  = 10
# Chin
CHIN      = 152
# Cheeks
CHEEK_L   = 234
CHEEK_R   = 454

# ── Colours ──────────────────────────────────────────────
BLACK  = (  0,   0,   0)
WHITE  = (255, 255, 255)
RED    = (  0,   0, 220)
ORANGE = (  0, 100, 255)
YELLOW = (  0, 220, 255)
CYAN   = (255, 220,  50)
GREEN  = ( 50, 200,  50)
PURPLE = (180,   0, 180)
DARK   = ( 10,  10,  10)

# ── Particle system ──────────────────────────────────────
MAX_FIRE   = 180
MAX_SMOKE  = 60
MAX_SPARK  = 80

class Particle:
    __slots__ = ['x','y','vx','vy','life','max_life','size','kind']
    def __init__(self):
        self.reset()
    def reset(self):
        self.life = 0

fire_pool  = [Particle() for _ in range(MAX_FIRE)]
smoke_pool = [Particle() for _ in range(MAX_SMOKE)]
spark_pool = [Particle() for _ in range(MAX_SPARK)]

def spawn_fire(mx, my, direction=0.0, spread=0.6):
    """Spawn a fire particle from mouth center."""
    for p in fire_pool:
        if p.life <= 0:
            p.x  = mx + random.uniform(-8, 8)
            p.y  = my + random.uniform(-4, 4)
            speed = random.uniform(4, 11)
            angle = direction + random.uniform(-spread, spread)
            p.vx = math.cos(angle) * speed
            p.vy = math.sin(angle) * speed
            p.life     = random.randint(18, 40)
            p.max_life = p.life
            p.size     = random.uniform(6, 20)
            p.kind     = 'fire'
            return

def spawn_smoke(nx, ny):
    for p in smoke_pool:
        if p.life <= 0:
            p.x  = nx + random.uniform(-5, 5)
            p.y  = ny
            p.vx = random.uniform(-0.4, 0.4)
            p.vy = random.uniform(-1.5, -0.5)
            p.life     = random.randint(20, 50)
            p.max_life = p.life
            p.size     = random.uniform(4, 10)
            p.kind     = 'smoke'
            return

def spawn_spark(mx, my, direction=0.0):
    for p in spark_pool:
        if p.life <= 0:
            p.x  = mx + random.uniform(-5, 5)
            p.y  = my + random.uniform(-5, 5)
            speed = random.uniform(6, 16)
            angle = direction + random.uniform(-0.8, 0.8)
            p.vx = math.cos(angle) * speed
            p.vy = math.sin(angle) * speed - random.uniform(0,3)
            p.life     = random.randint(8, 20)
            p.max_life = p.life
            p.size     = random.uniform(1, 4)
            p.kind     = 'spark'
            return

def update_and_draw_particles(frame, h, w):
    for pool in [fire_pool, smoke_pool, spark_pool]:
        for p in pool:
            if p.life <= 0:
                continue
            p.x  += p.vx
            p.y  += p.vy
            p.vy -= 0.08   # slight upward drift
            p.vx *= 0.97
            p.life -= 1
            ratio = p.life / p.max_life  # 1→0 as dies

            cx, cy = int(p.x), int(p.y)
            if not (0 <= cx < w and 0 <= cy < h):
                p.life = 0
                continue

            if p.kind == 'fire':
                # Core: white→yellow→orange→red as it ages
                if ratio > 0.7:
                    col = (50, int(220*ratio), 255)        # white-yellow
                elif ratio > 0.4:
                    col = (0, int(160*ratio), 255)         # orange
                else:
                    col = (0, int(60*ratio), int(200*ratio)) # red-dark
                r = max(2, int(p.size * ratio))
                # Glow halo
                halo_col = tuple(c//4 for c in col)
                cv2.circle(frame, (cx,cy), r+6, halo_col, -1)
                cv2.circle(frame, (cx,cy), r,   col,      -1)

            elif p.kind == 'smoke':
                gray = int(60 * ratio)
                r    = max(2, int(p.size * (1.5 - ratio)))  # grows as fades
                col  = (gray, gray, gray)
                overlay = frame.copy()
                cv2.circle(overlay, (cx,cy), r, col, -1)
                cv2.addWeighted(overlay, 0.25*ratio, frame, 1-0.25*ratio, 0, frame)

            elif p.kind == 'spark':
                col = (0, int(180*ratio), 255)
                r   = max(1, int(p.size * ratio))
                cv2.circle(frame, (cx,cy), r, col, -1)

# ── Eye glow ─────────────────────────────────────────────
def draw_eye_glow(frame, ex, ey, er, mode, lightning=False):
    """Draw glowing red/demonic/cyber eye."""
    if mode == 1:   # Dragon
        col_outer = (0, 0, 180);  col_inner = (0, 40, 255); col_pupil=(0,0,120)
    elif mode == 2: # Demon
        col_outer = (60, 0, 200); col_inner = (100, 0, 255); col_pupil=(20,0,80)
    elif mode == 3: # Skull
        col_outer = (180,180,180); col_inner=(220,220,220); col_pupil=(40,40,40)
    else:           # Cyber
        col_outer = (200,180,0);  col_inner=(255,220,0);   col_pupil=(80,60,0)

    # Outer glow rings
    for g in range(4,0,-1):
        alpha = 0.12 * g
        ov = frame.copy()
        cv2.circle(ov, (ex,ey), er+g*4, col_outer, -1)
        cv2.addWeighted(ov, alpha, frame, 1-alpha, 0, frame)
    # Eye white (tinted)
    cv2.ellipse(frame,(ex,ey),(er,int(er*0.65)),0,0,360,col_inner,-1)
    # Slit pupil (vertical)
    cv2.ellipse(frame,(ex,ey),(int(er*0.22),int(er*0.58)),0,0,360,col_pupil,-1)
    # Glint
    cv2.circle(frame,(ex-er//4,ey-er//4),max(2,er//5),WHITE,-1)

    if lightning:
        # Lightning bolt from eye
        lx, ly = ex, ey
        for _ in range(6):
            nx = lx + random.randint(10,30)*(1 if ex > frame.shape[1]//2 else -1)
            ny = ly + random.randint(-20,20)
            cv2.line(frame,(lx,ly),(nx,ny),(200,200,255),2)
            lx,ly=nx,ny

# ── Fire breath direction from face ──────────────────────
def get_fire_direction(lm, w, h):
    """Estimate head yaw → fire goes left or right of mouth."""
    nose_x = lm[NOSE_TIP].x * w
    center_x = w / 2
    # Slight downward angle to look like breath
    angle = math.radians(15)   # default: slight down
    if nose_x < center_x - 30:
        angle = math.radians(200)  # facing left
    elif nose_x > center_x + 30:
        angle = math.radians(-20)  # facing right
    return angle

# ── Horns ────────────────────────────────────────────────
def draw_horns(frame, fx, fy, face_w, mode):
    hw = int(face_w * 0.18)
    hh = int(face_w * 0.40)
    if mode in (1,2):  # Dragon / Demon horns
        col = (0,0,160) if mode==1 else (80,0,160)
        # Left horn
        pts_l = np.array([(fx-hw*2, fy),(fx-hw*3, fy-hh),(fx-hw, fy)],np.int32)
        # Right horn
        pts_r = np.array([(fx+hw*2, fy),(fx+hw*3, fy-hh),(fx+hw, fy)],np.int32)
        cv2.fillPoly(frame,[pts_l],col)
        cv2.fillPoly(frame,[pts_r],col)
        cv2.polylines(frame,[pts_l],True,(0,0,80),2)
        cv2.polylines(frame,[pts_r],True,(0,0,80),2)
    elif mode==3:  # Skull cracks
        cv2.line(frame,(fx,fy),(fx-hw,fy-hh//2),(60,60,60),2)
        cv2.line(frame,(fx,fy),(fx+hw,fy-hh//2),(60,60,60),2)
    elif mode==4:  # Cyber antenna
        cv2.line(frame,(fx-hw,fy),(fx-hw,fy-hh),(0,200,200),2)
        cv2.circle(frame,(fx-hw,fy-hh),4,(0,255,255),-1)
        cv2.line(frame,(fx+hw,fy),(fx+hw,fy-hh),(0,200,200),2)
        cv2.circle(frame,(fx+hw,fy-hh),4,(0,255,255),-1)

# ── Vignette overlay (pre-computed) ──────────────────────
_vignette_cache = {}
def get_vignette(h, w):
    key=(h,w)
    if key not in _vignette_cache:
        vig = np.zeros((h,w,3),dtype=np.uint8)
        cx,cy=w//2,h//2
        for y in range(h):
            for x in range(w):
                d=math.sqrt(((x-cx)/cx)**2+((y-cy)/cy)**2)
                v=int(min(255,d*d*180))
                vig[y,x]=(v,v,v)
        _vignette_cache[key]=vig
    return _vignette_cache[key]

def apply_vignette(frame, vig):
    # Subtract vignette (darkens edges)
    cv2.subtract(frame, vig, frame)

# ── Dark aura around face ────────────────────────────────
def draw_dark_aura(frame, fx, fy, face_w, mode):
    r = int(face_w * 0.8)
    col = {1:(0,0,100),2:(60,0,120),3:(40,40,40),4:(0,100,100)}.get(mode,(0,0,80))
    for g in range(5,0,-1):
        ov=frame.copy()
        cv2.circle(ov,(fx,fy),r+g*12,col,8)
        cv2.addWeighted(ov,0.08,frame,0.92,0,frame)

# ── Cheek markings ───────────────────────────────────────
def draw_markings(frame, lm, w, h, mode):
    lx=int(lm[CHEEK_L].x*w); ly=int(lm[CHEEK_L].y*h)
    rx=int(lm[CHEEK_R].x*w); ry=int(lm[CHEEK_R].y*h)
    if mode==1:  # Dragon scales — triangles
        col=(0,0,140)
        for i in range(3):
            offset=i*12
            cv2.line(frame,(lx-offset,ly-8),(lx-offset-8,ly+8),col,2)
            cv2.line(frame,(rx+offset,ry-8),(rx+offset+8,ry+8),col,2)
    elif mode==2: # Demon runes
        col=(100,0,160)
        cv2.line(frame,(lx-10,ly-10),(lx+10,ly+10),col,2)
        cv2.line(frame,(lx+10,ly-10),(lx-10,ly+10),col,2)
        cv2.line(frame,(rx-10,ry-10),(rx+10,ry+10),col,2)
        cv2.line(frame,(rx+10,ry-10),(rx-10,ry+10),col,2)
    elif mode==3: # Skull cracks
        cv2.line(frame,(lx,ly),(lx-20,ly-30),(80,80,80),1)
        cv2.line(frame,(rx,ry),(rx+20,ry-30),(80,80,80),1)
    elif mode==4: # Cyber grid lines
        col=(0,180,180)
        cv2.line(frame,(lx-15,ly),(lx+15,ly),col,1)
        cv2.line(frame,(lx,ly-10),(lx,ly+10),col,1)
        cv2.line(frame,(rx-15,ry),(rx+15,ry),col,1)
        cv2.line(frame,(rx,ry-10),(rx,ry+10),col,1)

# ── HUD text ─────────────────────────────────────────────
def hud_text(img, text, pos, scale=0.5, color=WHITE, thick=1):
    pos=(int(pos[0]),int(pos[1]))
    cv2.putText(img,text,pos,cv2.FONT_HERSHEY_DUPLEX,scale,BLACK,thick+3)
    cv2.putText(img,text,pos,cv2.FONT_HERSHEY_DUPLEX,scale,color,thick)

def fast_panel(img, x1,y1,x2,y2, col=(5,5,10)):
    x1,y1=max(0,x1),max(0,y1); x2,y2=min(img.shape[1],x2),min(img.shape[0],y2)
    if x2<=x1 or y2<=y1: return
    sub=img[y1:y2,x1:x2]
    dark=np.full_like(sub,col)
    cv2.addWeighted(dark,0.78,sub,0.22,0,sub)
    img[y1:y2,x1:x2]=sub
    cv2.rectangle(img,(x1,y1),(x2,y2),(40,40,60),1)

# ════════════════════════════════════════════════════════
MODE_NAMES = {1:"🐉 DRAGON", 2:"👿 DEMON", 3:"💀 SKULL", 4:"⚡ CYBER"}

def main():
    cap=cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,30)
    if not cap.isOpened():
        print("❌ Camera not found."); return

    ret,frame=cap.read()
    h,w=frame.shape[:2]

    # Pre-compute vignette
    print("⚙️  Pre-computing vignette...")
    vig=get_vignette(h,w)
    print("✅  Done. Camera ready.")

    mode=1              # 1=Dragon 2=Demon 3=Skull 4=Cyber
    lightning=False
    save_count=0
    prev_time=time.time()

    MOUTH_OPEN_THRESH = 0.04   # mouth open ratio (relative to face height)
    FIRE_RATE         = 2      # particles per frame when mouth open
    SMOKE_RATE        = 1      # smoke per frame always

    face_mesh=mp_face.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,         # needed for iris landmarks 468,473
        min_detection_confidence=0.60,
        min_tracking_confidence=0.55,
    )

    print("🐉 Dragon Face online! Keys: 1-4=Mode  L=Lightning  S=Save  Q=Quit")

    while True:
        ret,frame=cap.read()
        if not ret: break
        frame=cv2.flip(frame,1)

        # Darken scene for atmosphere
        np.multiply(frame,0.55,out=frame,casting="unsafe")
        frame=frame.astype(np.uint8)

        now=time.time()
        dt=min(now-prev_time,0.05)
        prev_time=now
        fps=1/max(dt,1e-6)

        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        results=face_mesh.process(rgb)

        mouth_open=False

        if results.multi_face_landmarks:
            for face_lms in results.multi_face_landmarks:
                lm=face_lms.landmark

                # ── Landmark coords ──────────────────────
                def pt(idx):
                    return int(lm[idx].x*w), int(lm[idx].y*h)

                upper_lip = pt(UPPER_LIP)
                lower_lip = pt(LOWER_LIP)
                mouth_l   = pt(MOUTH_LEFT)
                mouth_r   = pt(MOUTH_RIGHT)
                nose_pt   = pt(NOSE_TIP)
                nose_l    = pt(NOSE_L)
                nose_r    = pt(NOSE_R)
                forehead  = pt(FOREHEAD)
                chin_pt   = pt(CHIN)

                # Face bounding box
                xs=[int(lm[i].x*w) for i in range(0,468)]
                ys=[int(lm[i].y*h) for i in range(0,468)]
                fx=(min(xs)+max(xs))//2;  fy=(min(ys)+max(ys))//2
                face_w=max(xs)-min(xs)
                face_h=max(ys)-min(ys)

                # Mouth open detection
                mouth_gap=abs(lower_lip[1]-upper_lip[1])
                mouth_open = mouth_gap > face_h * MOUTH_OPEN_THRESH

                # Mouth center
                mx=(upper_lip[0]+lower_lip[0])//2
                my=(upper_lip[1]+lower_lip[1])//2

                # Fire direction
                fire_angle=get_fire_direction(lm,w,h)

                # Eye iris positions
                le_x,le_y=pt(LEFT_EYE_CENTER)
                re_x,re_y=pt(RIGHT_EYE_CENTER)
                eye_r=max(8,face_w//9)

                # ── Dark aura ────────────────────────────
                draw_dark_aura(frame,fx,fy,face_w,mode)

                # ── Horns ────────────────────────────────
                draw_horns(frame,fx,forehead[1]-int(face_h*0.05),face_w,mode)

                # ── Cheek markings ───────────────────────
                draw_markings(frame,lm,w,h,mode)

                # ── Spawn smoke from nostrils ────────────
                for _ in range(SMOKE_RATE):
                    spawn_smoke(nose_l[0], nose_l[1])
                    spawn_smoke(nose_r[0], nose_r[1])

                # ── Fire breath ──────────────────────────
                if mouth_open:
                    for _ in range(FIRE_RATE):
                        spawn_fire(mx,my,fire_angle,0.55)
                        spawn_spark(mx,my,fire_angle)
                    # Mouth glow
                    ov=frame.copy()
                    cv2.ellipse(ov,(mx,my),(mouth_gap+8,mouth_gap//2+6),
                                0,0,360,(0,80,255),-1)
                    cv2.addWeighted(ov,0.5,frame,0.5,0,frame)

                # ── Eyes ─────────────────────────────────
                draw_eye_glow(frame,le_x,le_y,eye_r,mode,lightning)
                draw_eye_glow(frame,re_x,re_y,eye_r,mode,lightning)

                # Skull mode: draw skull outline on face
                if mode==3:
                    # Jaw outline
                    jaw_pts=[(pt(i)) for i in [234,93,132,58,172,136,150,
                                                149,176,148,152,377,400,378,
                                                379,365,397,288,361,323,454]]
                    cv2.polylines(frame,[np.array(jaw_pts,np.int32)],False,(140,140,140),1)
                    # Teeth lines on mouth
                    tw=(mouth_r[0]-mouth_l[0])//5
                    for t_i in range(1,5):
                        tx=mouth_l[0]+t_i*tw
                        cv2.line(frame,(tx,upper_lip[1]),(tx,lower_lip[1]),(180,180,180),1)

                # Cyber mode: circuit lines
                if mode==4:
                    col=(0,160,160)
                    cv2.line(frame,forehead,(fx,fy-face_h//4),col,1)
                    cv2.line(frame,(fx-face_w//3,fy),(fx+face_w//3,fy),col,1)
                    cv2.circle(frame,(fx,fy),face_w//5,col,1)

        # ── Update & draw all particles ──────────────────
        update_and_draw_particles(frame,h,w)

        # ── Vignette ─────────────────────────────────────
        apply_vignette(frame,vig)

        # ── Mouth open indicator ─────────────────────────
        if mouth_open:
            hud_text(frame,"🔥 FIRE!",( w//2-35, h-60),0.8,(0,80,255),2)

        # ── HUD ──────────────────────────────────────────
        fast_panel(frame,0,0,w,34)
        hud_text(frame,f"{MODE_NAMES[mode]}",(12,24),0.55,
                 {1:(0,0,220),2:(100,0,200),3:(160,160,160),4:(0,200,200)}[mode])
        hud_text(frame,f"FPS:{fps:.0f}",(w-75,24),0.48,
                 GREEN if fps>20 else (YELLOW if fps>12 else (0,0,200)))
        hud_text(frame,f"{'⚡ LIGHTNING ON' if lightning else ''}",(w//2-70,24),
                 0.45,(180,180,255))

        fast_panel(frame,0,h-28,w,h)
        hud_text(frame,"1:Dragon 2:Demon 3:Skull 4:Cyber | L:Lightning S:Save Q:Quit",
                 (10,h-10),0.36,(100,120,140))

        cv2.imshow("🐉 Dragon Face — Open mouth to breathe fire!",frame)

        key=cv2.waitKey(1)&0xFF
        if   key==ord('q'): break
        elif key==ord('1'): mode=1
        elif key==ord('2'): mode=2
        elif key==ord('3'): mode=3
        elif key==ord('4'): mode=4
        elif key==ord('l'): lightning=not lightning
        elif key==ord('s'):
            fname=os.path.expanduser(f"~/Desktop/dragon_{save_count:03d}.png")
            cv2.imwrite(fname,frame); save_count+=1; print(f"📸 {fname}")

    cap.release(); cv2.destroyAllWindows(); face_mesh.close()
    print("🐉 Dragon offline.")

if __name__=="__main__":
    main()