



# E3E: Exploring 3D Entities

## 概述

项目目标是设计一个简单的 3D 物体主动探索任务。给定一个隐藏的 ShapeNet 风格 3D 模型，Agent 不能直接访问 mesh，只能通过 `photo` 和 `raycast` 工具获取信息，并最终判断物体类别。我们比较同一个多模态大模型在不同工具权限下的表现，分析主动探索和工具组合是否提升分类能力。

核心实验分为四组：

| Setting         | Agent 可用信息              | 目的                   |
| --------------- | --------------------------- | ---------------------- |
| A0 Single Image | 只给一张固定或随机视角图片  | 被动视觉 baseline      |
| A1 Photo-only   | 可多轮调用 `photo`          | 测试主动选择视角的作用 |
| A2 Raycast-only | 可多轮调用 `raycast`        | 测试稀疏几何探索能力   |
| A3 Full-tool    | 可调用 `photo` 和 `raycast` | 测试视觉与几何工具协同 |

最终输出包括：代码仓库、实验结果、报告 PDF、汇报 PPT、若干可视化案例。

## 架构设计

### 3D 部分

负责 3D 的同学需要读取 ShapeNet 等类似的 3D 模型数据集的测试集部分，将它们置于世界坐标中，归一化到 (0, 0, 0) 为中心，尺度大致正负 1 的大小。

为了防止出现各种穿模的问题，我们假想有一个半径为 r 的球壳，一台摄像机固定在上面，可以任意滑动，但保证指向球心。这样，我们就只需要两个球面角参数就可以得到 raycast 和 photo 工具的结果了。

raycast 需要返回类似于

```json
{
  "type": "raycast",
  "azimuth_deg": 45.0,
  "elevation_deg": 30.0,
  "radius": 2.5,
  "origin": [1.53, 1.53, 1.25],
  "direction": [-0.61, -0.61, -0.50],
  "hit": true,
  "distance": 1.34,
  "point": [0.71, 0.71, 0.58],
  "normal": [0.76, 0.42, 0.49],
  "cost": 0.1
}
```

的输出

photo 类似，给出一个图片路径即可

### Agent 部分

负责 Agent 的同学需要将这两个工具暴露给 agent。下面是 AI 给出的参考提示词，我们也可以优化它：

```
You are an agent solving a 3D object classification task under partial observation.

The hidden object is centered at (0, 0, 0) and approximately fits inside [-1, 1]^3.
You cannot directly access the mesh.
You can only use the tools provided below.

Allowed object classes:
chair, table, bench, sofa, mug, bottle, vase, bowl, airplane, car, lamp, vessel

Coordinate convention:
Both tools operate from a fixed sphere around the object.
You choose a viewing direction using:
- azimuth_deg: horizontal angle in degrees, range [-180, 180]
- elevation_deg: vertical angle in degrees, range [-75, 75]

Meaning of azimuth:
- 0 degrees: view from +x direction
- 90 degrees: view from +y direction
- 180 or -180 degrees: view from -x direction
- -90 degrees: view from -y direction

Meaning of elevation:
- 0 degrees: horizontal view
- positive values: view from above
- negative values: view from below

Available tools:

1. photo
Takes an image from the selected spherical direction, looking at the object center.

Action format:
{
  "tool": "photo",
  "args": {
    "azimuth_deg": float,
    "elevation_deg": float
  }
}

2. raycast
Casts one ray from the selected spherical direction toward the object center.
It returns:
- hit: whether the ray hits the object
- distance: distance from ray origin to first hit
- point: first hit point
- normal: surface normal at first hit

Action format:
{
  "tool": "raycast",
  "args": {
    "azimuth_deg": float,
    "elevation_deg": float
  }
}

Important rules:
- The raycast tool only gives raw geometric information.
- The raycast tool does not return images.
- Neither tool returns semantic labels.
- You must infer the object class from the observations.
- Prefer photo when you need global shape or silhouette.
- Prefer raycast when you want cheap geometric evidence from a direction.
- Do not repeat exactly the same action unless there is a clear reason.
- Use simple angles such as multiples of 15 or 30 degrees.
- If you are confident enough, finish instead of using more tools.

Current setting:
{setting}

Remaining budget:
{budget}

Observation history:
{history}

Choose the next action.

Return valid JSON only. Do not include Markdown, comments, or extra text.

Output format:
{
  "current_hypotheses": [
    {
      "class": "one of the allowed classes",
      "confidence": 0.0
    }
  ],
  "uncertainty": "what is still unclear",
  "action": {
    "type": "photo | raycast | finish",
    "args": {
      "azimuth_deg": 0.0,
      "elevation_deg": 0.0
    }
  },
  "reason": "why this action is useful"
}

If you choose finish, use this format:
{
  "current_hypotheses": [
    {
      "class": "one of the allowed classes",
      "confidence": 0.0
    }
  ],
  "uncertainty": "low | medium | high",
  "action": {
    "type": "finish",
    "args": {
      "predicted_class": "one of the allowed classes",
      "confidence": 0.0
    }
  },
  "reason": "why the current evidence is sufficient"
}
```
下一段则是所有查询都耗尽之后，我们给它一个过去的结果集合，让它来输出结果

```
Step 1:
Action: photo(azimuth_deg=0, elevation_deg=20)
Observation: image_path=results/images/sample_photo_0.png

Step 2:
Action: raycast(azimuth_deg=90, elevation_deg=0)
Observation:
hit=true
distance=1.42
point=[0.83, 0.0, 0.12]
normal=[0.95, 0.03, 0.29]

Step 3:
Action: raycast(azimuth_deg=-90, elevation_deg=0)
Observation:
hit=false
distance=null
point=null
normal=null
```

类似上面这样

```
You are given the full observation history from a 3D object exploration episode.

The hidden object belongs to exactly one of the following classes:
chair, table, bench, sofa, mug, bottle, vase, bowl, airplane, car, lamp, vessel

The object is centered at (0, 0, 0) and approximately fits inside [-1, 1]^3.

Observation types:
- photo: an image rendered from a chosen spherical direction
- raycast: a ray from a chosen spherical direction toward the object center, returning hit, distance, point, and normal

Important:
- Tools do not provide semantic labels.
- You must classify the object based only on the observation history.
- If evidence is ambiguous, choose the most likely class and list alternatives.

Observation history:
{history}

Return valid JSON only. Do not include Markdown, comments, or extra text.

Output format:
{
  "predicted_class": "one of the allowed classes",
  "confidence": 0.0,
  "evidence": [
    "specific evidence from the observations",
    "specific evidence from the observations"
  ],
  "alternative_classes": [
    {
      "class": "one of the allowed classes",
      "reason": "why it could also be this class"
    }
  ]
}
```

注意在发送 prompt 时还需要同时把 `photo` 对应的图片作为 image input 传给模型。

## 评价

主要的评价标准是：

1. 分类的正确率
2. 在最终给出分类时，调用工具的次数。
3. 是否能够合理地配合使用两个工具。既摸又看地去解决问题

