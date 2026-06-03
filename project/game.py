import cv2
import mediapipe as mp
import numpy as np
import pygame
import random
import math
import time
import os

WIDTH = 1280
HEIGHT = 720
ASSET = "assets"

print("Running from:", os.getcwd())

# ---------------- LOADERS ----------------

def load_png(path, size=None):
    if not os.path.exists(path):
        return None
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if size:
        img = cv2.resize(img, size)
    return img


def overlay_png(bg, fg, x, y):
    if fg is None:
        return bg

    h, w = fg.shape[:2]

    if x < 0 or y < 0 or x + w >= bg.shape[1] or y + h >= bg.shape[0]:
        return bg

    if fg.shape[2] == 4:
        alpha = fg[:, :, 3] / 255.0
        for c in range(3):
            bg[y:y+h, x:x+w, c] = (
                alpha * fg[:, :, c] +
                (1 - alpha) * bg[y:y+h, x:x+w, c]
            )
    else:
        bg[y:y+h, x:x+w] = fg

    return bg

blood_img = load_png(f"{ASSET}/effects/blood.png", (120, 120))

# ---------------- AUDIO ----------------

pygame.mixer.init()

def load_sound(path):
    try:
        if not os.path.exists(path):
            return None
        return pygame.mixer.Sound(path)
    except:
        return None

blood_sound = load_sound(f"{ASSET}/sounds/blood.mp3")
pistol_sound = load_sound(f"{ASSET}/sounds/pistol.mp3")
ak_sound     = load_sound(f"{ASSET}/sounds/ak47.mp3")


# ---------------- IMAGES ----------------

title_img  = load_png(f"{ASSET}/title.png",        (500, 120))
pistol_img = load_png(f"{ASSET}/guns/pistol.png",  (120, 80))
ak_img     = load_png(f"{ASSET}/guns/ak47.png",    (180, 90))
boss_img   = load_png(f"{ASSET}/boss/boss.png",    (220, 220))

zombie_imgs = []
for i in range(1, 6):
    img = load_png(f"{ASSET}/zombies/zombie{i}.png", (130, 130))
    if img is not None:
        zombie_imgs.append(img)


# ---------------- MEDIAPIPE ----------------

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ---------------- CAMERA ----------------

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)


# ---------------- GAME STATE ----------------

score      = 0
kills      = 0
selected_gun = "PISTOL"

last_shot   = 0
spawn_timer = 0
shake       = 0

smooth_x, smooth_y = WIDTH // 2, HEIGHT // 2
hand_visible = False          # True while index finger is detected


# ---------------- GUN UI ----------------
# Large side panels easy to hover over
pistol_panel = (10, HEIGHT - 320, 160, 140)
ak_panel     = (10, HEIGHT - 170, 160, 140)

DWELL_TIME  = 1.0      # seconds to hover before selecting
dwell_gun   = None     # which gun is currently being hovered
dwell_start = 0.0      # when the hover started


# ---------------- ZOMBIE ----------------

class Zombie:
    def __init__(self, boss=False):
        self.boss  = boss
        self.x     = random.randint(100, WIDTH - 200)
        self.y     = -150
        self.scale = 0.1
        self.speed = random.randint(4, 10)
        self.hp    = 15 if boss else 1
        self.img   = random.choice(zombie_imgs) if zombie_imgs else None

    def update(self):
        self.y += self.speed
        if self.scale < 1:
            self.scale += 0.03

    def draw(self, frame):
        img = boss_img if self.boss else self.img

        if img is None:
            cv2.circle(frame, (int(self.x), int(self.y)), 40, (0, 255, 0), -1)
            return

        w = int(img.shape[1] * self.scale)
        h = int(img.shape[0] * self.scale)

        if w < 5 or h < 5:
            return

        resized = cv2.resize(img, (w, h))
        overlay_png(frame, resized, int(self.x), int(self.y))


# ---------------- PARTICLES ----------------

class Particle:
    def __init__(self, x, y):
        self.x    = x
        self.y    = y
        angle     = random.uniform(0, 2 * math.pi)
        speed     = random.uniform(3, 12)
        self.dx   = math.cos(angle) * speed
        self.dy   = math.sin(angle) * speed
        self.life = 25

    def update(self):
        self.x  += self.dx
        self.y  += self.dy
        self.dy += 0.2
        self.life -= 1

class Blood:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.life = 12
        self.scale = 1.0

    def update(self):
        self.life -= 1
        self.scale += 0.05


# ---------------- LISTS ----------------

enemies   = []
particles = []
bloods    = []

# ---------------- MAIN LOOP ----------------

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    cross_x = smooth_x
    cross_y = smooth_y

    shoot      = False
    sound_lock = False

    # ---------------- HAND TRACKING ----------------

    if res.multi_hand_landmarks:
        hand_visible = True
        lm = res.multi_hand_landmarks[0].landmark

        # Direct snap to index fingertip (landmark 8) — minimal smoothing
        # 0.85 factor removes single-frame jitter but feels glued to the finger
        raw_x = int(lm[8].x * WIDTH)
        raw_y = int(lm[8].y * HEIGHT)

        smooth_x = int(smooth_x + (raw_x - smooth_x) * 0.85)
        smooth_y = int(smooth_y + (raw_y - smooth_y) * 0.85)

        cross_x, cross_y = smooth_x, smooth_y

        # SHOOT GESTURE — index finger pointing up
        index_up = lm[8].y < lm[6].y

        cooldown = 0.20 if selected_gun == "PISTOL" else 0.06

        if index_up and time.time() - last_shot > cooldown:
            shoot      = True
            last_shot  = time.time()
            sound_lock = True

        # ---------------- GUN SELECTION (dwell) ----------------

        fx, fy = cross_x, cross_y
        now = time.time()

        def in_panel(px, py, panel):
            return (panel[0] < px < panel[0] + panel[2] and
                    panel[1] < py < panel[1] + panel[3])

        hovering = None
        if in_panel(fx, fy, pistol_panel):
            hovering = "PISTOL"
        elif in_panel(fx, fy, ak_panel):
            hovering = "AK47"

        if hovering:
            if dwell_gun != hovering:
                dwell_gun   = hovering
                dwell_start = now
            elif now - dwell_start >= DWELL_TIME:
                selected_gun = dwell_gun
                dwell_gun    = None    # reset so it doesn't re-trigger
        else:
            dwell_gun = None

    else:
        # Hand left frame — freeze crosshair at last known position
        hand_visible = False
        cross_x, cross_y = smooth_x, smooth_y


    # ---------------- SPAWN ----------------

    spawn_timer += 1
    if spawn_timer > 18:
        spawn_timer = 0
        enemies.append(Zombie())


    # ---------------- GAME LOGIC ----------------

    for z in enemies[:]:

        z.update()

        # Remove zombies that walk off the bottom
        if z.y > HEIGHT + 50:
            enemies.remove(z)
            continue

        if shoot:

            zx = z.x + 50
            zy = z.y + 50

            dist = math.hypot(cross_x - zx, cross_y - zy)

            if dist < 120:
                # 🩸 BLOOD EFFECT
                if blood_img is not None:
                    bloods.append(Blood(zx, zy))

                # 🔊 BLOOD SOUND
                if blood_sound:
                    blood_sound.stop()
                    blood_sound.play()

                z.hp -= 1

                # Sound plays on the first hit per frame
                if sound_lock:
                    if selected_gun == "PISTOL" and pistol_sound:
                        pistol_sound.stop()
                        pistol_sound.play()
                    elif selected_gun == "AK47" and ak_sound:
                        ak_sound.stop()
                        ak_sound.play()
                    sound_lock = False

                for _ in range(30):
                    particles.append(Particle(zx, zy))

                score += 1

                if z.hp <= 0:
                    kills += 1
                    score += 49 if z.boss else 0

                    if z.boss:
                        shake = 35
                    else:
                        shake = max(shake, 10)

                    enemies.remove(z)


    # ---------------- PARTICLES ----------------

    for p in particles[:]:
        p.update()
        if p.life <= 0:
            particles.remove(p)

    # FIX 1: blood update and removal are both inside the for-loop
    for b in bloods[:]:
        b.update()
        if b.life <= 0:
            bloods.remove(b)


    # ---------------- DRAW ----------------

    for z in enemies:
        z.draw(frame)

    for p in particles:
        cv2.circle(frame, (int(p.x), int(p.y)), 2, (0, 0, 255), -1)

    if title_img is not None:
        overlay_png(frame, title_img, 20, 10)

    cv2.putText(frame, f"Score: {score}", (950, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.putText(frame, f"Kills: {kills}", (950, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # CROSSHAIR — red when tracking, grey when hand not detected
    cross_color = (0, 0, 255) if hand_visible else (120, 120, 120)
    cv2.circle(frame, (cross_x, cross_y), 25, cross_color, 2)
    cv2.circle(frame, (cross_x, cross_y),  5, cross_color, -1)

    # ---------------- GUN PANELS ----------------
    # Draw large selectable panels on the left with gun preview inside

    def draw_gun_panel(panel, label, gun_key, gun_preview_img):
        px, py, pw, ph = panel
        is_selected = (selected_gun == gun_key)
        is_hovering = (dwell_gun == gun_key)

        # Panel background (semi-transparent filled rect)
        overlay = frame.copy()
        bg_color = (0, 180, 0) if is_selected else (40, 40, 40)
        cv2.rectangle(overlay, (px, py), (px + pw, py + ph), bg_color, -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        # Border — bright green if selected, yellow if hovering, white otherwise
        border_color = (0, 255, 0) if is_selected else ((0, 255, 255) if is_hovering else (180, 180, 180))
        border_thick = 3 if is_selected else 2
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), border_color, border_thick)

        # Label
        cv2.putText(frame, label, (px + 10, py + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Gun preview image centred in panel
        if gun_preview_img is not None:
            gw = gun_preview_img.shape[1]
            gh = gun_preview_img.shape[0]
            gx = px + (pw - gw) // 2
            gy = py + (ph - gh) // 2 + 10
            overlay_png(frame, gun_preview_img, gx, gy)

        # Dwell progress arc
        if is_hovering:
            elapsed  = time.time() - dwell_start
            progress = min(elapsed / DWELL_TIME, 1.0)
            angle    = int(360 * progress)
            cx       = px + pw // 2
            cy       = py + ph - 18
            cv2.ellipse(frame, (cx, cy), (14, 14), -90, 0, angle,
                        (0, 255, 255), 3)

    draw_gun_panel(pistol_panel, "PISTOL", "PISTOL",
                   cv2.resize(pistol_img, (90, 55)) if pistol_img is not None else None)
    draw_gun_panel(ak_panel,     "AK47",   "AK47",
                   cv2.resize(ak_img,    (110, 55)) if ak_img    is not None else None)

    # ---------------- SCREEN SHAKE + RED BORDER BLINK ----------------

    if shake > 0:
        dx    = random.randint(-15, 15)
        dy    = random.randint(-15, 15)
        M     = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(frame, M, (WIDTH, HEIGHT))
        shake -= 1

        # Red vignette border — intensity pulses with remaining shake
        intensity = int(255 * (shake / 35))          # fades out as shake dies down
        blink     = int(abs(math.sin(shake * 0.8)) * intensity)  # oscillates for blink
        border_t  = 28                                # border thickness in px
        overlay   = frame.copy()
        # Top, bottom, left, right red bars
        cv2.rectangle(overlay, (0, 0),            (WIDTH, border_t),       (0, 0, blink), -1)
        cv2.rectangle(overlay, (0, HEIGHT - border_t), (WIDTH, HEIGHT),    (0, 0, blink), -1)
        cv2.rectangle(overlay, (0, 0),            (border_t, HEIGHT),      (0, 0, blink), -1)
        cv2.rectangle(overlay, (WIDTH - border_t, 0), (WIDTH, HEIGHT),     (0, 0, blink), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Hard bright red outline on top for the "blink" snap
        line_w = 4 if shake % 4 < 2 else 2          # alternates thick/thin each 2 frames
        cv2.rectangle(frame, (0, 0), (WIDTH - 1, HEIGHT - 1), (0, 0, 255), line_w)

    # FIX 2: blood draw is its own proper for-loop (not dangling outside the shake block)
    for b in bloods:
        if blood_img is None:
            continue
        size = int(120 * b.scale)
        if size < 5:
            continue
        img = cv2.resize(blood_img, (size, size))
        overlay_png(frame, img, int(b.x), int(b.y))

    cv2.imshow("Zombie Shooter", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    if key == ord('1'):
        selected_gun = "PISTOL"
    if key == ord('2'):
        selected_gun = "AK47"


cap.release()
cv2.destroyAllWindows()