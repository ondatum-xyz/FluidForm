# Decisions and findings

## Part 1: the simplifier

**A bucketed priority queue, not a binary heap.** The first version used a heap of every candidate edge and was only 2 to
5 times faster than Python. Profiling put most of the time in one tight loop, and replacing the heap confirmed it: on a
1.27M-triangle lattice the run went from 3.6 s to 1.2 s with nothing else changed. The priority is rounded into 1,024
steps, first in first out within a step. Only the order depends on it; every check is exact.

**The priority is the plane error plus 1e-4 of the squared edge length.** Flat regions cost exactly zero, and with no
second term one vertex swallows its neighbours and ends with over 100 triangles. Larger weights do worse on curved shapes:
at 1e-2 a sphere kept 9.5% more triangles than Python. At 1e-4 no case of 24 kept more than Python.

**An edge that fails is tried again when a triangle near it changes.** Python gets this from its repeated sweeps.

**One check is stricter than Python's.** Python's link condition counts common neighbours only. A tetrahedron passes it and
would fold into two triangles back to back; the turn limit stops that in practice. The kernel refuses it outright. It also
refuses a probe that reads NaN, which Python accepts.

**`stopping(...)` selects Python.** `min_fraction` says when to stop doing rounds, and the queue has none. A caller who
sets it gets the simplifier it belongs to. Build records therefore name what made the mesh: `simplifier: fluidform-core
0.1.0`, or `simplify_min_fraction` for Python. Rebuilding a record whose simplifier isn't available raises an error that
says so, rather than reporting a mismatch.

### Why surface area grows

Reproduced on the next-steps study's lattice (6 mm gyroid, 0.8 mm wall, 40 mm box) at a half-voxel tolerance: Python +13.6%,
the new kernel +15.3% with walls 1.2 voxels thick; +6.8% and +8.5% at 2.4 voxels. **The new kernel has it too**, slightly
more because it removes more triangles.

- Over 90% of the growth is on the gyroid's sheets, not at the edges where the box clips it.
- It is area that leans off the surface: 42% of the simplified area is tilted over 30 degrees, against 1.7% before.
- The vertices are not the cause. Their error is a tenth of the tolerance in root mean square, and putting them back
  exactly on the surface, with the same triangles, leaves +14.2% of the +15.3%.
- So the cause is long flat triangles across a saddle. Their corners are on the surface and their faces are not along it,
  as in Schwarz's lantern: distance can be small while area is wrong. A gyroid is a saddle everywhere; on a sphere, chords
  only cut inside, and the same tolerance shrinks area by 1.5%.

The tolerance bounds distance, and nothing in the rules bounds angle. Limiting the turn per collapse to 15 degrees brought
it to +2.1%, at 3.5 times the triangles (measured with the 1e-2 weight). The rules are unchanged. A caller who needs area
should use a tolerance of a tenth of a voxel (+0.5 to +1.0%).
