# Masked2Nanite - free Blender script: cut alpha-masked cards down to their silhouette

Foliage cards waste a lot of geometry. The typical grass or bush card is a rectangle with a photo on it: a good chunk of the quads sits in fully transparent space, and every one of them still gets submitted and rasterized. Masked pixels cost overdraw even where nothing shows. Before the mesh goes into Nanite, I want the geometry to match the texture - without modeling every blade by hand or running a grid decimate and hoping for the best.
<img width="1792" height="1232" alt="image" src="https://github.com/user-attachments/assets/8ae89cb5-fc48-4ea1-9d97-b9bde192dbeb" />

So I wrote a script that cuts the card in vector space instead of on a grid:

* Reads the alpha channel of the texture, traces the silhouette with marching squares at your threshold (sub-pixel contour, no staircase), smooths it with Chaikin, simplifies with Douglas-Peucker, then resamples the outline at a fixed world-space step in cm.
* Splits the mesh into islands by normal angle and cuts each flat island independently, so cards bent along a crease survive.
* Cards that share the same texture and UV rectangle are traced once and reused.
* New triangles inherit the island's material, UVs are set along the traced outline.
* Runs as a background job with a progress bar and Cancel; the report at the end lists islands and faces per object.

Usage: paste the script into the Text Editor and hit Run Script (Blender 4.0+, tested on 5.2). Select your cards, open the N panel > Masked2Nanite, tune:

* Alpha Threshold - 0.33 by default; lower keeps fainter edge pixels
* Step (cm) - density of the new outline
* Simplify (cm) - how aggressively the outline gets decimated
* Smoothing - Chaikin passes
* Plane Angle - normal tolerance for grouping faces into one island

Honest limitations:

* Needs UVs and an RGBA texture (or pick a specific image as the mask source).
* Geometry steeper than the plane angle gets skipped; the report tells you what and why.
* The silhouette is filled with a fan-ish triangle fill; Nanite re-chunks the topology anyway, so I didn't chase pretty triangulation.
* Original quads are deleted - keep a backup or Ctrl+Z.

Single .py file, no dependencies. If you throw your foliage sets at it, I want to hear about the edge cases - holes in the alpha are handled, but real-world cards always find something new.
