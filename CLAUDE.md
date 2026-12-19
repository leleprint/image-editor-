# House rules (print shop)

- Rispondi sempre al cliente in **italiano**.

## Production
- Logos with only a few flat colours are produced with **vinyl cutting (HTV)** on a plotter using
  **Siser EasyWeed** (90 micron PU film, sticky carrier); every cut is weeded by hand.
  Lines and gaps must be **>= 1.5 mm** at the printed size (distributor Stahls' guidance for EasyWeed;
  Siser publishes no official minimum). Lower the threshold only if the shop's own test cut proves it.
  The mockup report checks this per colour layer ("ink colour(s) ... -> vinyl (HTV, weeded by hand): OK / TOO THIN").
- When a logo is too thin for vinyl at the requested size, say so in the plan and give the minimum size
  that works, or suggest DTF (min ~0.5 mm). Never thicken the client's master logo silently.

## Client logos
- Dance Studio Bovolone: master logo = `dance-studio-logo.svg` (thin line, unchanged).
  A **bold variant** (`dance-studio-logo-bold.svg`: line x3.2, ring x2.4 inward, same shapes/colours/centring)
  is used **only for mockups**. Bold logo is vinyl-ready from ~225 mm wide (white line governs);
  below that use DTF.
- Text lockup (as printed on the club t-shirts): "DANCE STUDIO / BOVOLONE", two centred lines LEFT of the
  circle, colour = ring pink #EDCFD1 (same vinyl). Font on the shirt is unconfirmed; closest free match is
  URW Gothic Demi (Avant Garde clone). Proportions in circle diameters D: line 1 width 2.50 D, cap 0.263 D,
  baseline pitch 1.21 x cap, gap to circle 0.072 D, text block centre 0.07 D above circle centre.
  Files: dance-studio-logo-text.svg (master) / dance-studio-logo-bold-text.svg (mockups only).

- Teacher names (hoodie back): line 1 "Maestra" in Kaushan Script (closest free match to the old brush
  script), line 2 the name in URW Gothic Demi caps, centred, ring pink; script line 0.75x the name width.
  Script outlines are WELDED (overlapping joins merged) so the plotter cuts each word as one piece.
  Placement: name ~283 mm wide, top ~139 mm below the hood. File: maestra-benedetta.svg.

- Verona Dogs (LeLePrint client): front = "Verona Dogs" yellow, heart side; back = two dogs + ladder V logo,
  unchanged. Back phrase "Educazione e sport cinofili": Righteous (OFL, closest legible match to the
  Bauhaus-style "Verona Dogs"), logo yellow ~#F6EE13, ONE line centred under the V tip (client rejected two lines and full logo width),
  width 0.75 x logo, gap 0.07 x logo width (22.5 x 1.8 cm at a 30 cm logo; EasyWeed OK from ~21.5 cm wide,
  below that DTF).
  Same on t-shirt, raglan sweatshirt, long-sleeve and crop top.
  Back logo vectorised from the client's JPG (no vector supplied): on black garments only WHITE + YELLOW
  (black = shirt), yellow outline 2.2 mm at 30 cm around dogs + V (client asked thinner than 3 mm), white tucked 0.8 mm under the yellow.
  Eyes: big iris, only a thin (~0.3 mm) white line closes it above/below (eye white = ONE piece, do not over-fill with white); highlight = separate ~1 mm dot inside the pupil.
  Muzzle: ring outline smooth, no notches; no extra whisker tick on the right dog; whiskers stop ~0.8 mm before the nose.
  Production: back logo in DTF (white details < 1.5 mm even at 50 cm; yellow layer alone is vinyl-OK at 30 cm).
  Front "Verona Dogs" (font unidentified, Bauhaus-style; use the outlined file): slits = 0.56% of its width,
  so vinyl only from ~27 cm wide; heart-size (~10 cm) in DTF.

- Zahircocker (order #94565, Ferrara, 52 bags): Stamina BO7114 Hamelin black drawstring bag 34x42 cm, graphic 25 x 22.8 cm
  (30 cm fills the bag: too big) centred, top ~10 cm below the top edge; mockup photo = official 2000 px shot from
  assets.wordans.it (model_specifications/.../228106_original.jpg); printable vinyl + cut made in-house (shop draws the cut line itself: deliver only the
  clean transparent PNG, no bleed/outline). Lettering = 21.webp shapes by colour coverage (its alpha spills past the letters),
  flat cream #FAEBB8 / orange #FB8501, outlines retraced smooth; illustration edge premultiplied to black (no light rim);
  brown floor under the dogs removed, shoes and the orange dog's paws kept.

- Boys Gazzo (crest "2005 / BOYS GAZZO", ONLINE use only, not print): original = low-res JPG (tip cut by the frame);
  ChatGPT's "vector" was a WEBP raster (white hairlines, wobbly edges, blunt tip, A/Z of GAZZO almost touching).
  Rebuilt as true SVG: outer border = Bezier fit of the original, symmetric, pointed tip; inner border = exact
  offset (ring 62.8 px of 1875 = constant thickness); parallel diagonal band (~-20.4 deg) + 5 straight red stripes;
  text: ALL 13 characters traced from the client's sharp reference (25.jpg, 1660 px) per glyph in a rectified
  space (straight edges snapped, smooth curves, sharp corners incl. the inner notch of the 5); no font used
  (client rejected font shapes for 5, G, A). Letters keep the original spacing (A-Z gap ~5 px of 1875).
  ball = perfect circle + straight-sided patches (continuous seams). Colours red #D6241F, black #1E1A1B, white.

## Mockups
- Default placements follow `imgedit/mockup/placements.py`; always state assumptions (garment size, bag size).
- Always keep pixels outside the logo identical to the product photo (verified by the engine).

## Instagram posts (LeLePrint's own feed)
- 1080x1080, product cut out, fit in 1000 px (40 px margin), no shadow, no extra text. Garments are centred
  on the body axis (torso below the sleeves), not the bounding box: hanging sleeves spread unevenly.
  Background = house template, never modified: `tools/instagram/sfondo-bianco.png` for dark products,
  `sfondo-nero.png` for light ones (`tools/instagram/componi_post.py` picks by product luminance).
- Garments arrive on green screen on a valet stand (wooden neck hanger + black bar/hooks, wooden stand,
  white table): remove all of it, keep only the garment, edge may be trimmed a few mm
  (`tools/instagram/scontorna_capo.py`; wood is found by its brown-orange colour, so check brown garments by hand).
  Without a client contour: scontorna_capo.py -> straighten -> `tools/instagram/rifinisci_capo.py` (hanger knobs found by shape, removed by colour:
  keep ONLY the real garment, never rebuild/inpaint fabric (blurry); outline CLEAN and CONTINUOUS on shoulders, sleeves and both
  sides: no steps, bites or spikes; Filippo rejected ragged shoulders). Check every edge on magenta before composing.
  Shoulders: tools/instagram/spalle_capo.py BEFORE rifinisci_capo.py --senza-pomelli (hooks bridged with the smooth shoulder arc,
  real shoulders/collar kept; Filippo rejected flattened/chewed tops). Polo collars stand up: remove the tray pieces by hand.
  DARK garments (black/navy): scontorna_capo_scuro.py instead of scontorna_capo.py (garment = dark & not green; prints on the edge kept;
  stand below the hem cut), then rifinisci_capo.py --senza-legno (printed motifs like tortellini look like wood).
  Dark-garment HEM (stand bar, black wheels, grey table show under it): spalle_capo.py -> orlo_scuro.py -> rifinisci
  --senza-legno --senza-pomelli -> orlo_scuro_fondo.py (strips grey/brown fringe; STUB=<px> also cuts narrow black
  wheel stubs). Check the hem brightened x4 on magenta; if wheels are still glued to it, trace the real hem by hand
  with orlo_a_mano.py (x,y polyline). Hem corners may really hang lower than the middle: compare with the photo.
  FRONT views: the neck is always OPEN like the published posts: inside back, label and back band seen through the
  collar are removed, cut along the inner edge of the front rib (tools/instagram/apri_collo.py; polo: remove only the
  dark inside of the V between the standing collar wings). Never clone/paint over a label.
  Gadgets on the stand: scontorna_gadget.py (green ratio/threshold, wood, LIM box for tray/hooks); bags over the wooden frame:
  scontorna_poligono.py with a hand polygon of the body (loose cords/straps over wood are dropped).
  Gadgets: always remove the whole background, including inside rings; drop pieces cut by the photo edge.
  Client may send photos with their own contour already cut out (transparent line, shown white): keep only what is
  inside it (close small gaps in the line), then still remove leftover stand/table/green inside.
  ALWAYS improve the photo before composing (Filippo 19/12/2026): tools/instagram/migliora_foto.py on the cut-out
  (and on detail slides): tames reflections/over-exposure, deep blacks (not greyish) on dark products, brilliant
  print colours (vibrance), mild local contrast. Gentle, "a few degrees": the product must still look real.
  ALWAYS straighten the product before composing: rotate a few degrees until it is level (long straight edges,
  piping, seams; print text as a check); products shot sideways are turned so the print reads horizontally.
- Captions are written by Site Manager with its social rules (approved by Filippo 18/12/2026, see
  archivio/pubblicati/2026-12-18-laboratorio-danza-verona/PUBBLICATO.txt): never the client's name in text or
  hashtags, never print-technique names (except offer posts), no links ("👉 Link nel profilo"), only verified claims,
  5-8 lowercase hashtags incl. #leleprint #lavorirealizzati. Never tag a client unless the handle is confirmed.

## Archive (automatic, so the user's local Claude Code sees everything)
- `.claude/settings.json` hooks do it, the user never sends anything by hand:
  SessionStart = `git pull`; Stop (end of every reply) = `tools/archivio/archivia.py`, which copies the images
  received in chat to `archivio/immagini-ricevute/`, writes the readable chat to
  `archivio/conversazione/<date>-<session>.txt`, commits `archivio/` and pushes the current branch.
- Claude's only job: save every final client zip directly as `archivio/consegne/<Cliente>.zip` (replace the old one).
- Social: Site Manager (Claude session on Filippo's PC, title "Site Manager") publishes the posts. When Filippo
  approves a post, put it in `archivio/da-pubblicare/<yyyy-mm-dd>-<cliente>/` (numbered images, didascalia.txt,
  info.txt: type, order, client, technique, tag or NO tag, approval), commit + push, then send_message to the
  "Site Manager" session saying what to publish. It reports back with PUBBLICATO.txt / PROBLEMA.txt in the folder.
  Fully automatic (Filippo, 18/12/2026: "non chiedermi ogni volta il permesso"): when posts are ready, queue them,
  push and notify Site Manager straight away, without asking. Send Filippo the images at the same time; if he asks
  for a change, fix it and update the queue folder (Site Manager re-reads it before publishing).
  Do not ask Filippo for technique, city or handle: Site Manager knows them.

## Final delivery (ALWAYS, at the end of every job)
When a job is finished, without being asked, build ONE folder named after the client
(e.g. "Dance Studio Bovolone") with Italian names, zip it as "<Cliente>.zip" and send it:
  LEGGIMI.txt                 in Italian: what each file is, colours (hex), production notes
                              (vinyl EasyWeed OK / DTF needed, minimum sizes)
  01_Logo/                    official master logo(s): SVG + transparent PNG
  02_Logo_per_mockup/         bold/mockup-only variants (if any)
  03_File_taglio_plotter/     cut-ready SVGs, text converted to outlines, script fonts welded
  04_Mockup/                  final approved mockups only (drop rejected/removed ones)
  05_Font/                    every font file used + its licence file
File names: Italian, lowercase, hyphens (e.g. logo-cerchio.svg, maglietta-fronte.png).
Rebuild the zip after any later change so it always matches the latest approved versions.
