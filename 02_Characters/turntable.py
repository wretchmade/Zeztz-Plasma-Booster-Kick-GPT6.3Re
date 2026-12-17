"""Rebuild or verify the optional camera orbit files with Blender 5.2.
The studio is local, the character is a relative collection link. No mesh copy.
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P turntable.py -- check
"""
import bpy,math
from mathutils import Vector as V
def stage(s,k):
 group=bpy.data.collections.new('STUDIO   /   F12    ·    灯光与相机')
 s.collection.children.link(group)
 nights=k=='night'
 def obj(n,data,pt):
  o=bpy.data.objects.new(n,data);group.objects.link(o);o.location=pt;return o
 def aim(ob,p):ob.rotation_euler=(V(p)-ob.location).to_track_quat('-Z','Y').to_euler()
 def light(name,p,t,e,rgb,w,h):
  d=bpy.data.lights.new(name,'AREA');d.energy=e;d.shape='RECTANGLE';d.size=w;d.size_y=h;d.color=rgb
  o=obj('LIGHT  /  '+name,d,p);aim(o,t);o.hide_select=True
 def camera(name,p,t,lens):
  d=bpy.data.cameras.new(name);d.lens=lens;d.sensor_width=36;d.clip_start=.01;d.clip_end=45
  o=obj('LENS  /  '+name,d,p);aim(o,t);o.hide_select=True
  return o
 # Portrait frame, head to sole with a little lead room above the crest.
 z=1.006 if not nights else 1.009
 s.camera=camera('Front',(0.,-6.51,.762),(0.,0.,z),98.2)
 camera('Three-quarter',(3.47,-5.51,.865),(0.,0.,z),97.5)
 camera('Rear',(-2.42,6.04,.854),(0.,0.,z),97.5)
 camera('Detail',(-.53,-2.32,1.539),(0.,-.076,1.549),99.1)
 p=(0,0,1.07)
 light('Pearl  /  key',(-1.92,-2.56,3.39),(0.,-.03,1.24),289 if nights else 226,(1.,.94,.869),1.05,2.66)
 light('Soft strip  /  fill',(2.26,-1.6,1.6),p,146 if nights else 108,(.66,.819,1.),.51,2.41)
 light('Top silk',(.01,.49,4.56),p,196,(.786,.864,1.),1.56,.97)
 light('Steel  /  rim',(-1.56,1.27,2.01),p,329,(.513,.774,1.),.36,2.87)
 light('Amber  /  rim',(1.66,1.13,2.25),p,307,(1.,.845,.626),.41,2.81)
 light('Bounce',(.34,-2.72,.37),p,64 if nights else 51,(.873,.917,1.),1.68,.37)
 light('Facets',(-.32,-2.42,1.98),(0.,0.,1.61),27,(.918,.925,1.),.195,.55)
 # A continuous radial cyclorama. Narrow trailing light falls across the edge.
 me=bpy.data.meshes.new('Horizon | spun cove');verts=[(0.,0.,-.001)];faces=[]
 rings=[(.97,-.001),(2.0,-.001),(2.87,-.001),(3.25,.022),(3.659,.117),(3.973,.311),(4.18,.58),(4.29,.924),(4.335,1.411),(4.35,2.21),(4.35,4.2),(4.35,7.)]
 n=120
 for j,(rad,h) in enumerate(rings):
  for i in range(n):
   u=i*2*math.pi/n;verts.append((rad*math.sin(u),-rad*math.cos(u),h))
   x=1+j*n+i;y=1+j*n+(i+1)%n
   faces.append((0,x,y)if not j else (x-n,x,y,y-n))
 me.from_pydata(verts,[],faces);me.update()
 for f in me.polygons:f.use_smooth=True
 floor=obj('STAGE  /  cove',me,(0,0,0));floor.hide_select=True
 m=bpy.data.materials.new('Studio  /  charcoal slate');m.use_nodes=True
 tree=m.node_tree;nodes=tree.nodes
 def node(n,x,y):
  new=nodes.new('ShaderNode'+n);new.location=(x,y);return new
 def link(a,i,b,j):tree.links.new(a.outputs[i],b.inputs[j])
 coord=node('TexCoord',-1030,159);sep=node('SeparateXYZ',-838,83);link(coord,'Generated',sep,0)
 ramp=node('ValToRGB',-595,160)
 link(sep,'Z',ramp,0)
 rr=ramp.color_ramp;rr.interpolation='B_SPLINE';rr.elements[0].color=(.015,.019,.032,1);rr.elements[1].color=(.009,.012,.02,1)
 for u,col in [(.052,(.111,.163,.251)),(.154,(.211,.273,.37)),(.27,(.047,.072,.121)),(.44,(.006,.011,.021))]:
  rr.elements.new(u).color=(*col,1.)
 bs=nodes.get('Principled BSDF');link(ramp,'Color',bs,'Base Color');link(ramp,'Color',bs,'Emission Color')
 bs.inputs['Emission Strength'].default_value=.28
 bs.inputs['Roughness'].default_value=.56
 bs.inputs['Metallic'].default_value=.283
 noise=node('TexNoise',-650,-130);noise.inputs['Scale'].default_value=261.;noise.inputs['Detail'].default_value=4.65
 link(coord,'Generated',noise,'Vector')
 b=node('Bump',-282,-199);b.inputs['Strength'].default_value=.214;b.inputs['Distance'].default_value=.0047
 link(noise,'Fac',b,'Height');link(b,0,bs,'Normal')
 # Make the wall transparent to primary rays when viewed from the outside.
 tran=node('BsdfTransparent',28,534);g=node('NewGeometry',-257,640);mix=node('MixShader',365,330)
 link(g,'Backfacing',mix,0);link(bs,0,mix,1);link(tran,0,mix,2);link(mix,0,nodes.get('Material Output'),0)
 floor.data.materials.append(m)
 w=bpy.data.worlds.new('Studio ambient');w.use_nodes=True;s.world=w
 w.node_tree.nodes.get('Background').inputs[0].default_value=(.204,.247,.322,1.)
 w.node_tree.nodes.get('Background').inputs[1].default_value=.432
 s.render.engine='CYCLES';s.cycles.samples=64;s.cycles.use_denoising=True;s.cycles.device='CPU'
 s.render.use_motion_blur=False;s.render.use_compositing=False
 s.cycles.max_bounces=6;s.cycles.diffuse_bounces=2;s.cycles.glossy_bounces=3;s.cycles.transparent_max_bounces=12
 s.render.resolution_x=1360;s.render.resolution_y=2040;s.render.resolution_percentage=100
 s.render.image_settings.file_format='PNG';s.render.image_settings.color_depth='8';s.render.image_settings.color_mode='RGB'
 s.render.film_transparent=False
 s.render.filepath='//studio/'+k+'-'
 s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast'
 s.view_settings.exposure=-.65 if nights else -.788
 # Hide rigging clutter while editing. The cove does not occlude the figure.
 bpy.context.view_layer.update()
 for o in group.objects:o.hide_set(True)


import sys,json
from pathlib import Path
D=Path(__file__).resolve().parent
roles={'bolt':'Inazuma-Plasma','boost':'Plasma-Booster','night':'Shadow-Nightmare'}
def create(role):
 p=D/'animation'/(roles[role]+'.blend')
 dest=D/'studio'/p.name
 if dest.is_file():raise FileExistsError(dest)
 dest.parent.mkdir(parents=True,exist_ok=True)
 bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 start=bpy.context.scene
 names=[g.name for g in start.collection.children if not g.name.startswith('STUDIO')]
 assert names and not bpy.data.libraries
 bpy.ops.wm.read_factory_settings(use_empty=True)
 scene=bpy.context.scene
 scene.name=roles[role]+'   /   360'
 with bpy.data.libraries.load(str(p),link=True) as (original,requested):
  requested.collections=names
 for g in requested.collections:scene.collection.children.link(g)
 assert len(bpy.data.libraries)==1
 group=scene.collection.children[0]
 stage(scene,role)
 cam=scene.camera
 pivot=bpy.data.objects.new('TURN   /   360',None)
 scene.collection.objects.link(pivot)
 pivot.empty_display_size=.08
 cam.parent=pivot
 cam.data.lens=97.4
 for f,ang in [(1,0.),(193,math.tau)]:
  pivot.rotation_euler.z=ang
  pivot.keyframe_insert('rotation_euler',index=2,frame=f)
 anim=pivot.animation_data
 for layer in anim.action.layers:
  for strip in layer.strips:
   bag=strip.channelbag(anim.action_slot)
   if bag:
    for curve in bag.fcurves:
     for point in curve.keyframe_points:point.interpolation='LINEAR'
     curve.update()
 scene.frame_start=1;scene.frame_end=192;scene.render.fps=24;scene.render.fps_base=1.
 scene.render.filepath='//renders/'+role+'-'
 scene.render.image_settings.color_depth='16'
 scene['Display']='Frames 1 to 192 • 24 fps • Camera orbit • Edit the character in ../animation'
 for name,j in [('Front',1),('Three quarter',25),('Right',49),('Rear',97),('Left',145)]:
  scene.timeline_markers.new(name,frame=j)
 scene.frame_set(1)
 for screen in bpy.data.screens:
  for area in screen.areas:
   if area.type=='VIEW_3D':
    space=area.spaces.active
    space.region_3d.view_perspective='CAMERA'
    space.region_3d.view_camera_zoom=7
    space.overlay.show_overlays=False
    space.shading.type='SOLID'
    space.shading.color_type='MATERIAL'
 bpy.context.preferences.filepaths.save_version=0
 bpy.data.libraries[0].filepath='//../animation/'+p.name
 bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True,relative_remap=False,check_existing=False)
def review(role):
 p=D/'studio'/(roles[role]+'.blend')
 bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
 s=bpy.context.scene
 assert len(bpy.data.libraries)==1
 lib=bpy.data.libraries[0]
 assert lib.filepath.startswith('//') and Path(bpy.path.abspath(lib.filepath)).resolve()==D/'animation'/p.name
 assert s.frame_end==192 and s.render.fps==24 and s.camera and not s.camera.library
 active=[o for o in s.objects if o.library and o.type=='MESH'and not o.hide_render]
 assert any(o.name.startswith('Suit | tailored')for o in active)
 assert not any(o.is_missing for o in s.objects)
 assert all(f.driver.is_valid for o in s.objects if o.animation_data for f in o.animation_data.drivers)
 for j in (1,25,49,97,145,193):
  s.frame_set(j)
  p0=s.camera.matrix_world.translation
  if j==1:start=p0.copy()
  if j==193:assert(p0-start).length<.0001
  elif j>1:assert (p0-start).length>3.
  angle=s.camera.parent.rotation_euler.z
  assert abs(angle-(j-1)*math.tau/192)<.0001
  n=next(o for o in active if o.name.startswith('Suit | tailored'))
  body=n.evaluated_get(bpy.context.evaluated_depsgraph_get())
  assert len(body.data.vertices) in (24093,26949)
 print('VERIFIED',role,len(active),lib.filepath,flush=True)
if __name__=='__main__':
 args=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else []
 select=[k for k in args if k in roles] or list(roles)
 for role in select:
  if 'check'not in args:create(role)
  review(role)
