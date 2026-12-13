. ./_lib.sh
run 200 c_grid_edits.py 256 bake_box,offset_box+2,fillet_box_2,smoothen_box-2,bool_subtract
run 40 g_bake.py prims 256
run 50 g_bake.py csg 256
run 50 g_bake.py lattice 256
run 60 e_voxeliser.py csg 128
run 60 d_physics.py plate 96
