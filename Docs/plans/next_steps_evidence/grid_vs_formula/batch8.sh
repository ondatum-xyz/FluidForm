. ./_lib.sh
run 60 a_renderer.py prims 512
run 40 a_renderer.py prims 128
run 60 g_bake.py prims 512
run 70 b_edit_loop.py prims 512
run 40 b_edit_loop.py prims 128
run 100 c2_thin.py 256
