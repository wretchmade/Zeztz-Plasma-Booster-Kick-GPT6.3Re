"""Optional Blender side panel for this project's IK actors.
Run once in the Blender text editor if desired. No files are read or written.
"""
bl_info = {
    "name": "Plasma · Pose controls", "author": "Case 15",
    "version": (1, 0, 0), "blender": (5, 2, 0),
    "location": "View3D > Sidebar > Plasma", "category": "Rigging",
    "description": "Match IK and FK controls for the four limbs in the animation folder",
}
import bpy
import math
from mathutils import Quaternion

LIMBS = {
    "Arm": ("Upper", "Cuff", "Palm", "Hand_IK", "Elbow_Pole"),
    "Leg": ("Femur", "Shin", "Boot", "Foot_IK", "Knee_Pole"),
}
PARTS = (("Leg.L", "左腿"), ("Leg.R", "右腿"), ("Arm.L", "左臂"), ("Arm.R", "右臂"))

def supported(rig):
    if not rig or rig.type != 'ARMATURE':
        return False
    b = rig.pose.bones
    if 'Master' not in b:
        return False
    for key, _ in PARTS:
        if key not in b["Master"] or key not in rig.data.collections:
            return False
        if not all(s + key[-2:] in b for s in LIMBS[key[:-2]]):
            return False
    return True

def rotation_path(b):
    return {"QUATERNION":"rotation_quaternion", "AXIS_ANGLE":"rotation_axis_angle"}.get(b.rotation_mode, "rotation_euler")

def keyed(pairs, frame):
    for b, prop in pairs:
        b.keyframe_insert(data_path=prop, frame=frame, group=b.name)

def put_rotation(b, value):
    # Preserve Euler wraps / quaternion hemisphere across a switch.
    old = getattr(b, rotation_path(b)).copy()
    b.matrix = value
    if b.rotation_mode == 'QUATERNION':
        if b.rotation_quaternion.dot(old) < 0.0:
            q = b.rotation_quaternion.copy()
            q.negate()
            b.rotation_quaternion = q
    elif b.rotation_mode != 'AXIS_ANGLE':
        e = b.rotation_euler.copy()
        e.make_compatible(old)
        b.rotation_euler = e
    b.scale = (1.,1.,1.)

def pole_angle(axis, center, old, new):
    a = old - center
    b = new - center
    a -= axis * axis.dot(a)
    b -= axis * axis.dot(b)
    if min(a.length, b.length) < 2e-6:
        return 0.
    return math.atan2(axis.dot(a.cross(b)), a.dot(b))

def match(rig, key, ik, *, frame=None, reveal=True):
    """Match one limb at current evaluated frame. All transforms in rig space."""
    if not supported(rig) or key not in dict(PARTS):
        raise ValueError("请选择 animation 目录中带有 IK 控制的角色")
    bones = rig.pose.bones
    master = bones['Master']
    update = bpy.context.view_layer.update
    update()
    part, side = key[:-2], key[-2:]
    a, b, c, target, pole = [bones[n + side] for n in LIMBS[part]]
    chain = (a,b,c)
    twists = [bones['Roll_'+j.name] for j in (a,b) if 'Roll_'+j.name in bones]
    old = [j.matrix.copy() for j in chain]
    start, mid, end = [x.translation.copy() for x in old]
    axis = (end-start).normalized()
    old_weight = master[key]
    backup = [(x, x.matrix_basis.copy()) for x in (*chain, target, pole, *twists)]
    switch = '["' + key + '"]'
    try:
        if ik:
            offset = (mid-start) - axis * (mid-start).dot(axis)
            if offset.length <= 2e-6:
                offset = (pole.head-start) - axis*(pole.head-start).dot(axis)
            if axis.length < .999 or offset.length <= 2e-6:
                raise ValueError("关节共线，请轻微弯曲后再匹配")
            put_rotation(target, old[2])
            pos = mid + offset.normalized() * (.527 if part == 'Leg' else .41)
            goal = pole.matrix.copy()
            def set_angle(theta):
                goal.translation = start + Quaternion(axis,theta) @ (pos-start)
                pole.matrix = goal
                update()
                return pole_angle(axis, start, b.head.copy(), mid)
            master[key] = 1.
            rig.update_tag()
            theta = 0.
            error = set_angle(theta)
            # Some poses have non-neutral shoulder and thigh rolls. Only move
            # the guide about the limb axis, never lengthen either segment.
            for _ in range(3):
                if abs(error) < .000015:
                    break
                e = set_angle(theta+.005)
                slope = math.remainder(e-error, math.tau)/.005
                if abs(slope) < .01:
                    set_angle(theta)
                    break
                theta -= error/slope
                error = set_angle(theta)
            # Axial rotation is independent for each segment. The solver
            # sets the bending plane but does not know how the armour rolls.
            for spin, wanted in zip(twists, old):
                correction = spin.parent.matrix.to_quaternion().inverted() @ wanted.to_quaternion()
                angle = correction.to_swing_twist('Y')[1]
                y = spin.rotation_euler.y
                spin.rotation_euler.y = y + math.remainder(angle-y, math.tau)
            update()
        else:
            master[key] = 0.
            rig.update_tag()
            update()
            for j, wanted in zip(chain, old):
                put_rotation(j, wanted)
                j.location = (0.,0.,0.)
                update()
        delta = [(j.head-wanted.translation).length*1000 for j, wanted in zip(chain,old)]
        roll = [math.degrees(2.*math.acos(min(1.,abs(j.matrix.to_quaternion().normalized().dot(wanted.to_quaternion().normalized()))))) for j,wanted in zip(chain,old)]
        if not all(math.isfinite(d) for d in delta+roll) or max(delta) > 2.0 or roll[2] > .35:
            raise ValueError("本次匹配超出容差，已撤销。请检查可达范围或稍微弯曲关节")
    except Exception:
        master[key] = old_weight
        for item, mat in backup:
            item.matrix_basis = mat
        rig.update_tag()
        update()
        raise
    if frame is not None:
        controls = [(target,"location"),(target,rotation_path(target)),(pole,"location")] if ik else [(q,rotation_path(q)) for q in chain]
        if ik:
            controls += [(x,"rotation_euler") for x in twists]
        keyed([(master,switch)] + controls, frame)
    if reveal:
        rig.data.collections[key].is_visible = not ik
        if ik:
            for item in (target, pole):
                for group in item.bone.collections:
                    group.is_visible = True
    return delta, roll

class PLASMA_OT_match_limb(bpy.types.Operator):
    """在当前姿势匹配单肢。仅当时间线启用自动记录时写入当前帧"""
    bl_label = "匹配单肢"
    bl_idname = 'pose.plasma_match_limb'
    bl_options = {'REGISTER','UNDO'}
    limb: bpy.props.EnumProperty(name='肢体',items=[(k,s,k) for k,s in PARTS])
    ik: bpy.props.BoolProperty(name='切到 IK', default=True)
    @classmethod
    def poll(cls, context):
        return context.mode == 'POSE' and supported(context.object) and context.object.is_editable
    def execute(self, context):
        scene = context.scene
        f = scene.frame_current + scene.frame_subframe if scene.tool_settings.use_keyframe_insert_auto else None
        try:
            delta, roll = match(context.object, self.limb, self.ik, frame=f)
        except (ValueError,RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        s = "已记录当前帧" if f is not None else "未插帧"
        if max(roll[:2]) > 2.:
            s += " · 请复查上段扭转 %.1f°" % max(roll[:2])
        self.report({'INFO'}, "%s   %.3f mm   ·   %s" % (self.limb, max(delta), s))
        return {'FINISHED'}

class PLASMA_PT_poses(bpy.types.Panel):
    bl_label = "摆姿控制   /   Pose"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Plasma'
    @classmethod
    def poll(cls,context):
        return supported(context.object)
    def draw(self,context):
        root = self.layout
        rig = context.object
        if context.mode != 'POSE':
            root.label(text="按 Ctrl + Tab 进入姿态模式")
            return
        master = rig.pose.bones['Master']
        root.label(text='自动记录当前帧' if context.scene.tool_settings.use_keyframe_insert_auto else '预览模式  ·  未插帧',icon='KEY_HLT' if context.scene.tool_settings.use_keyframe_insert_auto else 'KEY_DEHLT')
        for key,label in PARTS:
            row = root.row(align=True)
            row.label(text=label)
            row.prop(master, '["'+key+'"]', text='', slider=True)
            for mode in (False,True):
                op = row.operator('pose.plasma_match_limb',text='IK' if mode else 'FK',depress=abs(master[key]-float(mode))<.001)
                op.limb=key
                op.ik=mode
        root.separator()
        root.label(text='显示控制骨')
        groups = rig.data.collections
        for x,y,l,r in [('Foot IK','Knee poles','脚底','膝盖'),('Hand IK','Elbow poles','手腕','肘部'),('Hand.L','Hand.R','左指','右指'),('Twist','Sash','轴向扭转','腰带')]:
            row = root.row(align=True)
            for k,s in ((x,l),(y,r)):
                if k in groups:
                    row.prop(groups[k],"is_visible",text=s,toggle=True)
        root.label(text='匹配前建议保存当前姿态')

CLASSES = (PLASMA_OT_match_limb, PLASMA_PT_poses)
def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
if __name__ == "__main__":
    register()
