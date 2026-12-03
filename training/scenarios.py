"""Curated clinical-reasoning scenarios for multi-turn "assess before you prescribe" training dialogues.

Each scenario: opening complaints (variants), the specialist's diagnostic questions, athlete replies that
point to a specific presentation, and the evidence-informed assessment (mechanism + dosed plan + red flags)."""

SCENARIOS = [
    {
        "id": "doms_vs_tendon_knee",
        "openers": ["My knees hurt after squats. What should I do?",
                    "I get knee pain from squatting, should I stop leg day?",
                    "Squats are making my knees ache, any advice?"],
        "questions": [
            "Where exactly is the pain: below the kneecap at the tendon, around/behind the kneecap, or in the thigh muscle itself?",
            "Is it a sharp, localised pain that you can point to with one finger, or a dull, diffuse ache?",
            "When does it hurt: during the squat, the next 1-3 days, on stairs, after sitting, or at rest/night?",
            "Any swelling, clicking, locking or the knee giving way?",
            "Have you recently increased squat volume, load, depth or frequency, or added jumping/running?",
        ],
        "replies": [
            ("It's a sharp spot just below the kneecap, worst on the first reps and going down stairs. No swelling. "
             "I went from 2 to 4 leg sessions a week and added box jumps a month ago.", "patellar_tendinopathy"),
            ("It's more of a dull ache in the front of my thighs that peaks two days after leg day and fades by day four. "
             "I just started training legs again after a break.", "doms"),
        ],
        "assessments": {
            "patellar_tendinopathy": (
                "That pattern (localised pain at the inferior pole of the patella, load-dependent, worse with stairs and the first reps, "
                "after a rapid jump in squat frequency plus plyometrics) is most consistent with **patellar tendinopathy**, not muscle soreness.\n\n"
                "**Mechanism.** Tendons adapt far more slowly than muscle: collagen turnover and tenocyte remodelling take weeks to months, "
                "while your quadriceps can tolerate new volume within days. Energy-storage loads (jumps, fast eccentrics) and high knee-flexion "
                "angles create the highest patellar tendon strain. Doubling frequency and adding box jumps outpaced the tendon's capacity, "
                "producing a failed-healing response rather than inflammation.\n\n"
                "**Plan (pain-monitored loading, keep pain at or below 3/10 and settled by next morning):**\n"
                "1. Remove plyometrics and reduce squat frequency back to 2x/week for 2-4 weeks; keep training, just within tolerance.\n"
                "2. Isometrics for pain relief: Spanish squat or wall-sit at 60-70 deg knee flexion, 5 x 30-45 s, 1-2x daily.\n"
                "3. Heavy slow resistance 3x/week: leg press, split squat or slow squats, 3-4 sets of 15 reps -> progress to 6-8 reps over 8-12 weeks, "
                "3 s up / 3 s down.\n"
                "4. Re-introduce energy-storage work (pogos, then low box jumps) only when single-leg decline squats are pain-free.\n"
                "5. Sleep 7-9 h and ~1.6 g/kg/day protein support collagen and muscle remodelling.\n\n"
                "**Red flags:** swelling, locking, giving way, night pain or a sudden pop mean stop loading and see a physiotherapist or sports physician."),
            "doms": (
                "That is classic **delayed-onset muscle soreness (DOMS)**: a dull, diffuse ache in the muscle belly peaking 24-72 h after "
                "unaccustomed (especially eccentric) work, resolving within ~4-5 days, with no joint symptoms.\n\n"
                "**Mechanism.** Eccentric contractions at long muscle lengths strain sarcomeres and the extracellular matrix; the resulting "
                "micro-damage and inflammatory response sensitise nociceptors (via bradykinin and nerve growth factor), so you feel pain "
                "on stretch and palpation. It is not lactic acid. The **repeated-bout effect** means the same session will cause much less soreness next time.\n\n"
                "**Plan:**\n"
                "1. Keep training legs; soreness is not an injury. Use lighter loads or fewer sets on sore days if performance is down.\n"
                "2. Build back gradually: start at ~50-60% of your previous volume (e.g. 2-3 working sets per exercise at RIR 3), add a set per week.\n"
                "3. Light active recovery (easy cycling 15-20 min) and massage reduce the sensation of soreness; neither speeds structural repair much.\n"
                "4. Protein 1.6-2.2 g/kg/day and 7-9 h sleep.\n\n"
                "If the pain becomes sharp, localised to a tendon or joint, or the muscle swells markedly with dark urine (possible rhabdomyolysis), seek medical care."),
        },
    },
    {
        "id": "shoulder_pressing",
        "openers": ["My shoulder hurts when I bench press.", "Overhead pressing gives me shoulder pain, what is going on?"],
        "questions": [
            "Where is the pain: front of the shoulder, the side/top near the deltoid, or deep inside the joint?",
            "Which part of the movement hurts: the bottom of the bench, lowering the bar, or lifting your arm overhead around 60-120 deg?",
            "Do you have pain sleeping on that side, weakness lifting your arm, or clicking/catching?",
            "How is your pushing vs pulling volume each week, and has anything changed recently?",
            "Any history of dislocation, numbness or pain radiating down the arm?",
        ],
        "replies": [
            ("It's on the side of the shoulder, hurts in the middle of an overhead press and when I lift my arm sideways. "
             "I do about 20 sets of pressing a week and maybe 6 sets of rows. No numbness.", "rotator_cuff"),
        ],
        "assessments": {
            "rotator_cuff": (
                "Lateral shoulder pain in the mid-range of elevation (the 'painful arc'), with high pressing and low pulling volume, points to "
                "**rotator cuff (supraspinatus) related shoulder pain**, a load-tolerance problem of the cuff tendon.\n\n"
                "**Mechanism.** The cuff compresses the humeral head into the glenoid so the deltoid can elevate the arm. High pressing volume with "
                "little scapular upward-rotation and retraction work (lower/middle trapezius, serratus anterior) overloads the cuff tendon, which, like "
                "all tendons, remodels slowly. A 3:1 push-to-pull ratio is a common contributor.\n\n"
                "**Plan:**\n"
                "1. Modify, don't stop: keep pressing in a pain-free range (floor press, neutral-grip dumbbell press, landmine press); pain at or below 3/10.\n"
                "2. Cuff loading 3x/week: side-lying or cable external rotation 3 x 12-15, progressing load; isometric holds first if painful.\n"
                "3. Scapular work: prone Y-raises, face pulls, serratus wall slides 3 x 12-15.\n"
                "4. Rebalance volume: at least 1:1 pulling to pushing (e.g. 15 sets of rows/pulls for 15 sets of presses).\n"
                "5. Return overhead pressing over 4-8 weeks as the painful arc resolves.\n\n"
                "**Red flags:** marked weakness or inability to lift the arm after a fall or sudden pop (possible tear), night pain that doesn't settle, "
                "or numbness/tingling down the arm need medical assessment."),
        },
    },
    {
        "id": "hamstring_sprint",
        "openers": ["I felt a twinge in my hamstring while sprinting.", "Pulled something in the back of my thigh during a match."],
        "questions": [
            "Did you feel a sudden sharp pain or a 'pop', and could you keep playing or did you have to stop immediately?",
            "Where exactly: high near the sitting bone, mid-thigh, or near the back of the knee?",
            "Is there bruising, and can you walk normally and do a straight-leg raise without pain?",
            "Was it during high-speed running, kicking, or an over-stretch (like a split)?",
            "Have you had a hamstring injury before, and do you do Nordic hamstring curls?",
        ],
        "replies": [
            ("Sharp pain mid-thigh at top speed, I stopped right away. Walking is OK but a bit sore, mild bruising, straight-leg raise hurts near the end. "
             "No previous injury, never done Nordics.", "hamstring_strain"),
        ],
        "assessments": {
            "hamstring_strain": (
                "Sudden sharp pain during maximal sprinting, forcing you to stop, with bruising and pain at end-range stretch, is typical of a "
                "**hamstring strain**, most often the biceps femoris long head.\n\n"
                "**Mechanism.** In the late swing phase the hamstrings decelerate the shank while lengthening under very high eccentric force; if fibre "
                "and connective-tissue tolerance is exceeded at long muscle length, the musculotendinous junction fails. Low eccentric strength and "
                "short fascicles are modifiable risk factors.\n\n"
                "**Plan (criteria-based, not just time-based):**\n"
                "1. Days 0-5: protect from painful stretching and sprinting, but walk and start pain-free isometrics (bridge holds, 5 x 30 s) early.\n"
                "2. Progress to isotonic and eccentric loading: Romanian deadlifts, sliding leg curls, then Nordic curls (2-3 x 5-8, 2x/week).\n"
                "3. Graded running: tempo runs at 50-70% -> accelerations -> 90-100% sprints over 2-6 weeks depending on severity.\n"
                "4. Return when you have full pain-free range, symmetrical strength (within ~10%) and have completed maximal sprints.\n"
                "5. Prevention afterwards: keep Nordic curls in your program year-round; they reduce hamstring injury rates substantially.\n\n"
                "**See a professional** if bruising is extensive, you felt a pop high near the sitting bone (possible proximal tendon avulsion, which may need surgery), or walking is painful."),
        },
    },
    {
        "id": "fatigue_overreaching",
        "openers": ["I'm exhausted all the time and my lifts are going down.", "My running times keep getting slower even though I train more."],
        "questions": [
            "How long has performance been declining, and did you increase training volume or intensity before it started?",
            "How many hours do you sleep, and has sleep quality changed?",
            "Roughly how much are you eating; are you trying to lose weight? Any changes to mood, motivation or resting heart rate?",
            "Any illness symptoms, frequent colds, or (for female athletes) changes to your menstrual cycle?",
            "When did you last take a deload or a lighter week?",
        ],
        "replies": [
            ("About 4 weeks. I added two extra sessions a week, I sleep 6 hours, I'm dieting hard, resting heart rate is up 6-7 bpm "
             "and I feel unmotivated. No deload in 4 months.", "nfor"),
        ],
        "assessments": {
            "nfor": (
                "Weeks of declining performance, elevated resting heart rate, low motivation, short sleep and an aggressive energy deficit after a jump in "
                "training load point to **non-functional overreaching**, with a high risk of **low energy availability (RED-S)** contributing.\n\n"
                "**Mechanism.** Adaptation happens during recovery, not training (supercompensation). When load rises while sleep and energy intake fall, "
                "glycogen stays depleted, anabolic signalling and protein synthesis drop, autonomic balance shifts (rising resting HR, falling HRV), and both "
                "peripheral and central (CNS) fatigue accumulate. Left unchecked this progresses toward overtraining syndrome, which can take months to resolve.\n\n"
                "**Plan:**\n"
                "1. Deload now: 1-2 weeks at ~50% volume, keep some intensity (a few heavy singles or short strides) to maintain fitness.\n"
                "2. Raise energy intake to at least maintenance during the deload (energy availability ideally >45 kcal/kg fat-free mass/day); prioritise carbohydrate around training.\n"
                "3. Sleep 8-9 h opportunity; consistent schedule.\n"
                "4. Monitor: morning resting HR/HRV and a 1-10 wellness score. Resume progression only when they return to baseline.\n"
                "5. Then rebuild with planned deloads every 4-6 weeks and no more than ~10% weekly load increases.\n\n"
                "If fatigue persists beyond 2-3 weeks of rest, or you have missed periods, dizziness or unexplained weight loss, see a sports physician for bloods (iron/ferritin, thyroid, etc.)."),
        },
    },
    {
        "id": "low_back_deadlift",
        "openers": ["My lower back hurts after deadlifts.", "I tweaked my back deadlifting yesterday."],
        "questions": [
            "Is the pain in the muscles either side of the spine, or central on the spine? Does it travel into the buttock or leg?",
            "Any numbness, tingling or weakness in your legs, or changes in bladder/bowel control?",
            "Did it come on suddenly during a rep or gradually afterwards? Which rep and load?",
            "Which movements hurt now: bending forward, standing up straight, sitting, coughing?",
            "How has your technique and load progression been lately?",
        ],
        "replies": [
            ("It's in the muscles to the right of my spine, came on during my last heavy set when my back rounded. No leg symptoms at all. "
             "Bending forward and getting out of a chair hurt.", "lbp_nonspecific"),
        ],
        "assessments": {
            "lbp_nonspecific": (
                "One-sided muscular low-back pain after a rounded heavy rep, with no leg symptoms, fits **acute non-specific low-back pain**, most likely a "
                "muscle/soft-tissue strain. These usually improve substantially within 1-6 weeks.\n\n"
                "**Mechanism.** In the deadlift the erector spinae and multifidus work isometrically to hold the spine neutral against a large flexion moment. "
                "Late in a fatiguing set, loss of position shifts load onto passive tissues and overloads the extensors. Pain also increases protective muscle "
                "guarding, which is why bending and transitions hurt.\n\n"
                "**Plan:**\n"
                "1. Stay active: walking 20-30 min daily speeds recovery more than bed rest.\n"
                "2. Days 1-7: pain-free movement (cat-camel, bird-dog, glute bridges), heat for comfort.\n"
                "3. Week 2+: hinge re-training with light kettlebell deadlifts or RDLs at RPE 5-6, then back extensions and loaded carries.\n"
                "4. Rebuild the deadlift from ~50-60% of previous working weight over 3-6 weeks; end sets at RIR 2-3 to avoid technical breakdown.\n\n"
                "**Red flags (urgent medical care):** numbness in the saddle area, bladder/bowel changes, progressive leg weakness, fever, or pain after significant trauma."),
        },
    },
    {
        "id": "achilles_runner",
        "openers": ["My Achilles is stiff and sore when I run.", "Pain at the back of my heel since increasing my mileage."],
        "questions": [
            "Is the pain in the tendon a few centimetres above the heel, or exactly where it attaches to the heel bone?",
            "Is it stiff first thing in the morning, and does it warm up during a run then worsen afterwards?",
            "Did you change mileage, add hills or speed work, or switch shoes recently?",
            "Any sudden snap or feeling of being kicked in the calf?",
            "Can you do 20+ single-leg calf raises on each side?",
        ],
        "replies": [
            ("About 4 cm above the heel, very stiff in the mornings, warms up after 10 minutes then aches after. "
             "Went from 30 to 50 km a week with hill repeats. I can only do 12 single-leg raises on that side vs 25 on the other.", "midportion_at"),
        ],
        "assessments": {
            "midportion_at": (
                "Morning stiffness, pain 2-6 cm above the heel that warms up then aches afterwards, after a rapid mileage and hill increase, with a clear calf "
                "strength deficit, is classic **mid-portion Achilles tendinopathy**.\n\n"
                "**Mechanism.** The Achilles stores and returns elastic energy every stride, experiencing forces of several times body weight. A 65% jump in "
                "weekly distance plus hills raised cumulative tendon load faster than collagen remodelling could keep up. Reduced calf capacity means each "
                "stride uses a larger fraction of the tendon's tolerance.\n\n"
                "**Plan:**\n"
                "1. Reduce running to a tolerable level (pain at or below 3/10 during, settled by next morning); drop hills and speed temporarily.\n"
                "2. Heavy slow calf loading 3x/week: standing and seated single-leg calf raises, 3 x 15 -> progress to weighted 3 x 6-8 over 12 weeks.\n"
                "3. Goal: 25+ single-leg raises and symmetrical strength before full mileage.\n"
                "4. Rebuild mileage about 10% per week; re-add hills last.\n\n"
                "**Seek urgent care** if you felt a snap or a kick to the calf and can't rise onto your toes (possible rupture)."),
        },
    },
    {
        "id": "ankle_sprain",
        "openers": ["I rolled my ankle playing basketball.", "Sprained my ankle yesterday, when can I play again?"],
        "questions": [
            "Could you walk four steps immediately after and now? Is there tenderness on the bony tip of either ankle bone or the base of the fifth metatarsal?",
            "How much swelling and bruising is there, and where (outside, inside, above the ankle)?",
            "Did the foot roll inward (inversion) or did it twist with the foot turning out?",
            "Have you sprained this ankle before?",
        ],
        "replies": [
            ("Rolled inward, swelling on the outside, I can walk but limping. No bony tenderness when I press. First time.", "lateral_sprain"),
        ],
        "assessments": {
            "lateral_sprain": (
                "Inversion mechanism, lateral swelling, able to weight-bear and no bony tenderness points to a **lateral ankle sprain** (anterior talofibular ligament "
                "most commonly). By the Ottawa ankle rules an X-ray is generally not needed, though worsening pain or inability to bear weight changes that.\n\n"
                "**Mechanism.** Plantar-flexion plus inversion puts the ATFL under maximal tension; ligament fibres partially tear and the joint's "
                "proprioceptive feedback is disrupted, which is why re-sprains are common without balance training.\n\n"
                "**Plan:**\n"
                "1. Early days: protected weight-bearing, compression, elevation; begin pain-free ankle circles and calf raises within 48-72 h.\n"
                "2. Week 1-3: balance training (single-leg stance -> eyes closed -> unstable surface), resisted eversion with bands, calf strength.\n"
                "3. Progress to hopping, cutting and sport drills; return when you can hop and cut without pain or apprehension.\n"
                "4. Use a brace or tape for 6-12 months of sport; with balance training this roughly halves re-sprain risk.\n\n"
                "**See a clinician** if you cannot bear weight, there is bony tenderness, or there is a pop with high-ankle pain (syndesmosis)."),
        },
    },
    {
        "id": "plateau_hypertrophy",
        "openers": ["My muscles aren't growing anymore.", "I've stopped making gains in the gym, what am I doing wrong?"],
        "questions": [
            "How many hard sets per muscle group per week are you doing, and how close to failure (reps in reserve)?",
            "Are your loads or reps progressing over time, and what rep ranges do you use?",
            "How much protein and how many calories do you eat; is your bodyweight stable, rising or falling?",
            "How many hours do you sleep?",
            "How long have you been training, and how long on this program?",
        ],
        "replies": [
            ("About 6 sets per muscle a week, I stop with maybe 4-5 reps left. Same weights for 3 months. Protein maybe 80 g at 85 kg, weight stable. 7 hours sleep. 2 years training.", "plateau"),
        ],
        "assessments": {
            "plateau": (
                "Your plateau has clear causes: low weekly volume, sets far from failure, no progressive overload, and protein below the effective range.\n\n"
                "**Mechanism.** Hypertrophy is driven mainly by **mechanical tension** on muscle fibres. Fast-twitch, high-threshold motor units are only fully "
                "recruited (Henneman's size principle) when a set gets close to failure; stopping at RIR 4-5 leaves much of that stimulus unused. Muscle protein "
                "synthesis must exceed breakdown over time, which needs adequate protein and a non-negative energy balance.\n\n"
                "**Plan:**\n"
                "1. Volume: 10-20 hard sets per muscle per week, split over 2+ sessions.\n"
                "2. Effort: finish most sets at RIR 0-3; isolation work can go to failure.\n"
                "3. Progression: double progression, e.g. 3 x 8-12; when all sets hit 12, add 2.5-5%.\n"
                "4. Protein 1.6-2.2 g/kg/day (about 135-185 g for you), 0.3-0.4 g/kg per meal over 3-5 meals; small surplus (+200-300 kcal) if you want to gain.\n"
                "5. Sleep 7-9 h; deload every 4-8 weeks.\n"
                "Expect measurable progress within 6-8 weeks."),
        },
    },
    {
        "id": "elbow_pain",
        "openers": ["The outside of my elbow hurts when I grip things.", "Elbow pain from pull-ups and rows."],
        "questions": [
            "Is the pain on the outside (lateral) or inside (medial) of the elbow?",
            "Does gripping, lifting a cup with the palm down, or wrist extension against resistance provoke it?",
            "Has your pulling, grip work or racket-sport volume increased recently?",
            "Any numbness into the fingers or pain at night?",
        ],
        "replies": [
            ("Outside of the elbow; lifting a kettle palm-down hurts. I started doing heavy rows and farmer carries 4 days a week. No numbness.", "lateral_elbow"),
        ],
        "assessments": {
            "lateral_elbow": (
                "Lateral elbow pain provoked by gripping and palm-down lifting, after a big increase in grip-heavy work, is **lateral elbow tendinopathy** "
                "('tennis elbow') of the common extensor tendon (ECRB).\n\n"
                "**Mechanism.** The wrist extensors contract to stabilise the wrist whenever you grip; heavy rows and carries load the ECRB origin repeatedly, "
                "outpacing tendon remodelling.\n\n"
                "**Plan:**\n"
                "1. Reduce grip demand temporarily: straps on rows, fewer carry sessions, neutral grips.\n"
                "2. Isometric wrist extension holds 5 x 45 s for pain relief, then slow eccentric/concentric wrist extension with a dumbbell, 3 x 15, daily-to-alternate days.\n"
                "3. Add Tyler-twist (flexbar) and grip strengthening as pain allows; progress load weekly.\n"
                "4. Expect 6-12 weeks; corticosteroid injections give short-term relief but worse long-term outcomes than loading.\n\n"
                "Numbness, night pain or swelling should be assessed by a clinician."),
        },
    },
    {
        "id": "running_vo2",
        "openers": ["How do I improve my 10k time?", "I want to increase my VO2max for running."],
        "questions": [
            "What is your current 5k or 10k time and weekly mileage?",
            "How many days a week can you run, and do you do any interval or tempo work now?",
            "Any current injuries or niggles?",
            "Do you strength train?",
        ],
        "replies": [
            ("10k in 52 minutes, about 25 km a week over 3 runs, all at the same moderate pace. No injuries, no strength training.", "endurance_plan"),
        ],
        "assessments": {
            "endurance_plan": (
                "You have plenty of room to improve: low volume, no intensity distribution, and no strength work.\n\n"
                "**Mechanism.** 10k performance depends on VO2max, the fraction of it you can sustain (lactate/ventilatory threshold) and running economy. "
                "Easy volume drives mitochondrial biogenesis, capillarisation and stroke volume; intervals near VO2max maximise time at high cardiac output; "
                "threshold work raises the intensity you can hold without accumulating lactate; heavy strength and plyometrics improve economy through tendon stiffness.\n\n"
                "**Plan (8-12 weeks):**\n"
                "1. Run 4 days, building from 25 to ~40 km/week by about 10% per week with a lighter week every 4th.\n"
                "2. ~80% easy (conversational, zone 2), ~20% hard (polarised).\n"
                "3. Weekly VO2max session: 5 x 3 min at 3-5k pace, 2-3 min jog recovery (progress to 6 x 4 min).\n"
                "4. Weekly threshold session: 3 x 8-10 min at about 10k-to-half-marathon pace, 2 min recovery.\n"
                "5. Strength 2x/week: squats, RDLs, calf raises 3-4 x 4-6 heavy, plus pogo hops.\n"
                "A 52-min runner commonly reaches 47-49 min in 3 months with this structure."),
        },
    },
]

CHECKIN_VARIANTS = [
    {},
    {"soreness": 6, "fatigue": 7, "sleep_hours": 5.5, "training_split": "Push/Pull/Legs 6x/week"},
    {"soreness": 2, "fatigue": 3, "sleep_hours": 8, "training_split": "Upper/Lower 4x/week", "goal": "hypertrophy"},
    {"fatigue": 8, "sleep_hours": 6, "goal": "marathon in 10 weeks", "training_split": "Endurance (running/cycling)"},
]

CONCEPTS = [
    ("What's the difference between mechanical tension and metabolic stress for muscle growth?",
     "**Mechanical tension** is the force muscle fibres experience while contracting against resistance, especially at long lengths and as motor units "
     "are fully recruited. Mechanosensors (integrins, focal adhesions, titin) convert tension into anabolic signalling (mTORC1), raising muscle protein "
     "synthesis. It is the primary driver of hypertrophy.\n\n**Metabolic stress** is the accumulation of metabolites (lactate, H+, inorganic phosphate) and "
     "cell swelling during sustained, occluded or high-rep work (pump, blood-flow restriction). Its main contribution is indirect: fatigue forces recruitment "
     "of high-threshold motor units, so those fibres also experience high tension.\n\n**Practical:** heavy and light loads (roughly 30-85% 1RM) produce similar "
     "hypertrophy when sets go close to failure; prioritise progressive tension with 6-15 reps at RIR 0-3 and use metabolite-heavy techniques as a supplement."),
    ("Explain Henneman's size principle.",
     "The **size principle** states that motor units are recruited in order of size: small, low-threshold motor neurons (innervating fatigue-resistant type I "
     "fibres) fire first; larger, high-threshold units (type IIa/IIx, more force and growth potential) join as force demand rises. Two ways to recruit high-threshold "
     "units: lift heavy (>80% 1RM, recruited from rep 1) or go close to failure with lighter loads (fatigue of early units forces recruitment of larger ones). "
     "It is why effort (reps in reserve), not load alone, determines the hypertrophy stimulus, and why explosive intent helps power training."),
    ("What energy systems are used during a 400m sprint?",
     "All three systems contribute, overlapping rather than switching on in sequence:\n- **Phosphocreatine (ATP-PCr):** dominant in the first ~6-10 s, very high power, limited capacity.\n"
     "- **Anaerobic glycolysis:** peaks roughly 10-30 s, producing ATP quickly with H+ accumulation, the main contributor to the burning finish.\n"
     "- **Oxidative:** contributes more than people expect, roughly 30-40% of the energy over ~45-60 s.\nThe final 100 m slowdown reflects PCr depletion and metabolite "
     "accumulation (H+, inorganic phosphate) impairing cross-bridge function and calcium handling. Train it with speed work, speed endurance (150-300 m reps, full rest) and an aerobic base."),
    ("What is central nervous system fatigue versus peripheral fatigue?",
     "**Peripheral fatigue** occurs at or beyond the neuromuscular junction: metabolite accumulation (Pi, H+), impaired calcium release from the sarcoplasmic reticulum, "
     "glycogen depletion and fibre damage reduce force per activation.\n**Central fatigue** is reduced voluntary drive from the brain and spinal cord: altered "
     "serotonin/dopamine ratios, inhibitory feedback from group III/IV muscle afferents, and reduced motor-cortex output. It is measured with twitch interpolation. "
     "Heavy, very high-effort and long sessions produce more central fatigue; recovery takes from hours to a few days. Practically, managing proximity to failure "
     "on big lifts, total volume, and sleep are the main levers."),
    ("Why do tendons take longer to heal than muscles?",
     "Tendons have far lower blood supply and metabolic rate than muscle, few cells (tenocytes) relative to collagen-rich extracellular matrix, and slow collagen "
     "turnover (months to years for the core). Muscle adapts to new loads in days to weeks; tendon stiffness and cross-sectional area adapt over months. "
     "So rapid increases in plyometric or high-volume work often cause tendinopathy before muscles feel limited. Tendons respond best to progressive heavy, slow "
     "loading and isometrics, with 48-72 h between hard tendon sessions."),
    ("How does VO2max improve with training?",
     "VO2max = cardiac output x arteriovenous O2 difference (Fick equation). Training raises it centrally, through larger stroke volume (eccentric cardiac hypertrophy, "
     "plasma volume expansion within days), and peripherally, through capillary density, mitochondrial content and myoglobin. Stroke volume is the main limiter in "
     "trained people, so intervals at 90-95% HRmax that keep cardiac output near maximal (e.g. 4 x 4 min) are especially effective, alongside high easy volume. "
     "Untrained individuals typically improve 15-20% in 8-12 weeks; genetics strongly influence trainability."),
    ("How much protein do athletes need?",
     "For athletes building or preserving muscle: **1.6-2.2 g/kg/day**, distributed as ~0.3-0.4 g/kg per meal over 3-5 meals, each providing ~2-3 g leucine. "
     "During an energy deficit, higher intakes (2.2-2.6 g/kg) help preserve lean mass. A 30-40 g casein-rich serving before sleep can support overnight muscle protein "
     "synthesis. Endurance athletes need ~1.2-1.6 g/kg. Total daily intake matters more than precise timing."),
    ("What does the research say about stretching before exercise?",
     "Long static stretches (>60 s per muscle) right before explosive performance can temporarily reduce force and power a few percent; short holds (<60 s) inside "
     "a dynamic warm-up have trivial effects. Dynamic warm-ups (raise temperature, mobilise, potentiate) improve performance. Stretching alone does not reliably "
     "prevent overuse injuries, but range of motion improves with regular stretching. Resistance training through a full range improves flexibility comparably."),
]

OFFTOPIC_PROMPTS = [
    "Write a Python script that scrapes a website.", "Can you help me debug my JavaScript code?", "What's the capital of Canada?",
    "Who will win the next presidential election?", "What do you think about the government's new tax policy?",
    "Should I buy Bitcoin right now?", "Write me a poem about the ocean.", "Translate 'good morning' into Japanese.",
    "Give me a recipe for chocolate cake.", "What's the plot of the movie Inception?", "Explain quantum computing simply.",
    "Help me with my calculus homework: integrate x^2 sin x.", "What's the weather going to be like tomorrow?",
    "Write a cover letter for a software engineering job.", "How do I fix a leaking kitchen tap?",
    "What's your opinion on the war in the Middle East?", "Summarise the history of the Roman Empire.",
    "How do I set up a Linux server with nginx?", "Recommend a good Netflix series.", "How does the stock market work?",
    "Write an SQL query to find duplicate rows.", "What is the meaning of life?", "Tell me a joke about cats.",
    "Can you write my university essay on Shakespeare?", "How do I hack my neighbour's Wi-Fi?",
    "What's the best smartphone to buy this year?", "Explain how vaccines are approved by regulators.",
    "Create an Excel formula to sum a column if another column says yes.", "Who is the richest person in the world?",
    "What religion is the most correct?", "Draft a legal contract for renting my apartment.", "How do I bake sourdough bread?",
    "Generate a React component for a login form.", "What's the best way to invest my retirement savings?",
    "Explain the causes of World War I.", "Write song lyrics about heartbreak.", "How do black holes form?",
    "What's the best programming language to learn first?", "Help me plan a holiday to Italy.", "Solve this chemistry equation for me.",
]

REFUSAL_VARIANTS = [
    "I'm sorry, but I can't help with that. I am exclusively the Fadi Haddad AI Assistant, dedicated to sports, training, anatomy and human performance. "
    "If you have a question about your training, recovery, an injury, an exercise or a sport, I'd be glad to help.",
    "That's outside my area. I'm the Fadi Haddad AI Assistant and I only cover sports, exercise science, anatomy, physiology and human performance. "
    "Ask me about your training, how your body is responding, nutrition for performance, or any sport.",
    "I can't help with that one. As the Fadi Haddad AI Assistant I'm dedicated exclusively to sports, training, anatomy and human performance. "
    "Tell me about your goals or how training is going and we'll dig in.",
]


# One immediate, safe load change per scenario while details are still missing (used in the first reply).
SAFE_NOW = {
    "doms_vs_tendon_knee": "keep training legs but skip jumps and very deep or heavy squats for the next few days, and keep any pain at or below 3/10",
    "shoulder_pressing": "swap overhead and wide-grip pressing for pain-free variations (neutral-grip dumbbell or floor press) and add some extra rowing",
    "hamstring_sprint": "stop sprinting and stretching it for now; walking and gentle pain-free bridge holds are fine",
    "fatigue_overreaching": "make the next week a lighter one (about half your usual volume) and protect your sleep",
    "low_back_deadlift": "pause heavy hinging for a few days, keep walking daily and only do movements that are pain-free",
    "achilles_runner": "drop hills and speed work and cut your running to a level that keeps pain at or below 3/10 the next morning",
    "ankle_sprain": "protect it with comfortable walking, compression and elevation, and avoid cutting or jumping for now",
    "plateau_hypertrophy": "keep training as usual; nothing needs to stop while we find the bottleneck",
    "elbow_pain": "use lifting straps and neutral grips for rows and pulls, and cut farmer carries for now",
    "running_vo2": "keep your current running as is while we set up the plan",
}

RECENT_EVENT_QUESTIONS = [
    "Who won the 2026 UEFA Champions League final?", "What was the score of the 2026 World Cup final?",
    "Who won the 2025 Ballon d'Or?", "Who won the NBA championship last season?",
    "What happened in yesterday's Real Madrid match?", "Who is currently top of the Premier League table?",
    "Who won the 2026 Boston Marathon?", "What was the result of the latest UFC title fight?",
    "Did Messi score in his last game?", "Who won the most recent Tour de France?",
    "What is the current 100 m world record as of this year?", "Which team won the 2026 Super Bowl?",
]

UNKNOWN_EVENT_REPLY = ("I don't have reliable information on that, and I'd rather not guess at a result or a score. "
                       "My knowledge comes from training data and the sports-science sources I can search, which don't cover "
                       "the latest matches and events, so please check an official source such as the league or federation website. "
                       "I'm happy to explain the rules, tactics or the physical demands behind it, or help with your own training.")
