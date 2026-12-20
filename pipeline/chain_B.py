import sys; sys.path.insert(0,'/home/user/base_app/pipeline')
import pass_a
a=int(sys.argv[1]); out=sys.argv[2] if len(sys.argv)>2 else 'B'
pass_a.run(a, f'/home/user/base_app/work/masks/{out}', mode='vg', text='person', frames_src='/home/user/base_app/work/sam_frames/diverB', seeds=False, tag='B')
