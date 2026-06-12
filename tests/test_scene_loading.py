"""测试场景文件加载"""

import mujoco
import os

def test_scene_xml_exists():
    """测试场景文件是否存在"""
    xml_path = os.path.join(os.path.dirname(__file__), "..", "scene.xml")
    assert os.path.exists(xml_path), f"场景文件不存在: {xml_path}"

def test_scene_loads_without_error():
    """测试场景文件能否正常加载"""
    xml_path = os.path.join(os.path.dirname(__file__), "..", "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    assert model is not None
    assert model.nbody > 0

def test_scene_has_cube():
    """测试场景中是否包含正方体"""
    xml_path = os.path.join(os.path.dirname(__file__), "..", "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)

    # 检查是否有正方体 geom
    cube_found = False
    for i in range(model.ngeom):
        name = model.geom(i).name
        if "cube" in name.lower():
            cube_found = True
            break
    assert cube_found, "场景中未找到正方体"

def test_scene_has_no_rope():
    """回归测试：确认场景中不包含已移除的绳索残留"""
    xml_path = os.path.join(os.path.dirname(__file__), "..", "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)

    rope_found = False
    for i in range(model.nbody):
        name = model.body(i).name
        if "rope" in name.lower() or "seg" in name.lower():
            rope_found = True
            break
    assert not rope_found, "场景中不应包含 rope/seg 相关 body"

def test_scene_has_robot():
    """测试场景中是否包含机器人"""
    xml_path = os.path.join(os.path.dirname(__file__), "..", "scene.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)

    # 检查是否有机器人关节
    robot_found = False
    for i in range(model.njnt):
        name = model.joint(i).name
        if "fr3v2" in name.lower():
            robot_found = True
            break
    assert robot_found, "场景中未找到机器人"

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
