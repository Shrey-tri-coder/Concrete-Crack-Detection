# 2-minute video script — Concrete Crack Detection (CE 235)
Shreyansh Tripathi · 24B0726 · ≈ 300 words ≈ 2:00 at a relaxed pace

| # | Slide | Time | Say |
|---|---|---|---|
| 1 | Title | 0:00–0:12 | Hi, I'm Shreyansh Tripathi, roll number 24B0726. For my CE 235 project I asked a simple question: can machine learning spot cracks in concrete automatically, and which kind of model does it best? |
| 2 | The problem | 0:12–0:27 | Cracks are the first warning sign in concrete structures, but inspection is still done by eye: slow, subjective and sometimes unsafe. So my objective was to classify small image tiles as cracked or uncracked, and compare three methods. |
| 3 | Data | 0:27–0:47 | I used SDNET2018 from Utah State University: 56 thousand tiles cut from 230 photos of bridge decks, walls and pavements. Only 15 percent are cracked. After removing duplicate and blank tiles, I split the data by photograph, so the test set only contains structures the models never saw. |
| 4 | Methods | 0:47–1:05 | I compared three methods. Logistic Regression and Random Forest both use 49 features I engineered: edges, morphology, a ridge filter and texture. The third is a small CNN trained from scratch on raw pixels. All three were tuned on validation data and tested only once. |
| 5 | Results | 1:05–1:22 | The CNN won clearly: a PR-AUC of 0.715, against 0.525 for Random Forest and 0.474 for Logistic Regression, with an F1 of 0.65. Its curves sit above the others at every operating point, and the difference is highly significant. |
| 6 | Why it works | 1:22–1:38 | Grad-CAM shows why. The network has learned to look at the crack itself, even though it was only told whether a tile had a crack, not where. Its mistakes make physical sense too: it misses faint cracks on rough aggregate and is fooled by pits and voids. |
| 7 | Key findings | 1:38–1:53 | Three takeaways. First, learned features beat hand-crafted ones. Second, for the classical models, better features matter more than a fancier classifier. Third, as a screening tool the CNN catches 80 percent of cracks while flagging under a third of the tiles. |
| 8 | Conclusion | 1:53–2:00 | Next steps would be full-resolution images, transfer learning and pixel-level crack maps. Thank you for watching. |

**Slides:** `CE235_Presentation_Shreyansh_Tripathi_24B0726.pdf` in this folder (same 8 slides as the online deck).

**Recording tip:** open the slides full-screen (PDF viewer, or the online deck → Present) and record the screen with voice-over, e.g. Windows Game Bar `Win + Alt + R`; or download the online deck as .pptx and use PowerPoint → Record. Keep it under 2:00.
