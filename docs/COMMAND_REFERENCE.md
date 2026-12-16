# Command reference

Every command below is reachable through all four transports -- the Python facade (``Studio.call``), HTTP (`POST /rpc`), stdio (one JSON object per line) and the DSL -- with the same name, the same arguments and the same structured errors. This file is generated from the command registry by `scripts/make_docs.py`; do not edit it by hand.

- **Product**: KARTIK AI STUDIO 1.0.0
- **Commands**: 66 (plus 85 aliases an agent may reach for)
- **Scene ops**: 26
- **Transports**: HTTP (`/rpc`, `/events`, `/capabilities`, `/file`), stdio, in-process, DSL scripts

## Request and reply shape

```json
{
 "cmd": "object.add",
 "args": {
  "name": "hero",
  "primitive": "cube"
 },
 "session_id": "optional",
 "id": "correlation-1"
}
```

```json
{
 "ok": true,
 "id": "correlation-1",
 "session_id": "s-1",
 "revision": 4,
 "result": {
  "name": "hero"
 }
}
```

```json
{
 "ok": false,
 "id": "correlation-2",
 "error": {
  "code": "validation_error",
  "message": "light.energy must be >= 0.0, got -5.0",
  "detail": [
   "energy",
   "intensity",
   "power"
  ],
  "hint": "use lumens instead"
 }
}
```

- A failed command answers **200 with `ok: false`** on HTTP: the transport worked, the command did not. Non-2xx is reserved for transport faults (bad JSON, unknown route, auth).
- Extra top-level keys are folded into `args`, so `{"cmd": "object.move", "object": "a", "to": [1,2,3]}` is legal; protocol keys (`cmd`, `args`, `session_id`, `id`, `method`, `params`, `revision`, `pretty`) never leak into the command.
- Every mutation advances `revision`. Reads report it inside `result`. A stale `revision` is how a client notices another writer touched the scene.

## Aliases

Agents invent names. These are accepted and normalised before dispatch:

| Alias | Command |
|---|---|
| `animate` | `render.animation` |
| `animate.keyframe` | `keyframe.set` |
| `animation.key` | `keyframe.set` |
| `batch` | `scene.apply` |
| `budget.plan` | `stream.plan` |
| `build` | `scene.recipe` |
| `camera.animate` | `camera.move` |
| `camera.animate_move` | `camera.move` |
| `camera.autoframe` | `camera.frame` |
| `camera.create` | `camera.add` |
| `camera.frame_object` | `camera.frame` |
| `camera.pick` | `camera.set` |
| `camera.set_active` | `camera.set` |
| `capabilities` | `system.capabilities` |
| `capture` | `scene.capture` |
| `doctor` | `system.doctor` |
| `encode` | `video.encode` |
| `encode.video` | `video.encode` |
| `history` | `session.history` |
| `job.status.get` | `job.status` |
| `jobs.list` | `job.list` |
| `keyframe.add` | `keyframe.set` |
| `keyframe.create` | `keyframe.set` |
| `light.create` | `light.add` |
| `light.preset` | `light.rig` |
| `light.rig.apply` | `light.rig` |
| `lights.add` | `light.add` |
| `lights.preset` | `light.rig` |
| `lights.rig` | `light.rig` |
| `machine` | `system.machine` |
| `material.assign` | `material.set` |
| `material.create` | `material.add` |
| `material.preset` | `material.add` |
| `material.use` | `material.set` |
| `memory.plan` | `stream.plan` |
| `mesh.primitive` | `object.primitive` |
| `object.assign_material` | `material.set` |
| `object.create` | `object.add` |
| `object.delete` | `object.remove` |
| `object.primitive.add` | `object.primitive` |
| `object.rename` | `scene.apply` |
| `object.set_material` | `material.set` |
| `object.transform` | `object.move` |
| `physics.bake` | `physics.simulate` |
| `physics.rigid` | `physics.simulate` |
| `physics.run` | `physics.simulate` |
| `ping` | `system.ping` |
| `post.apply` | `post.process` |
| `post.process_image` | `post.process` |
| `profile.set` | `render.still` |
| `redo` | `session.redo` |
| `render.animation` | `render.animation` |
| `render.frame` | `render.still` |
| `render.image` | `render.still` |
| `render.lowres` | `render.thumbnail` |
| `render.mp4` | `render.animation` |
| `render.png` | `render.still` |
| `render.quick` | `render.preview` |
| `render.run` | `render.still` |
| `render.viewport` | `render.preview` |
| `run_script` | `script.run` |
| `scene.append` | `scene.import` |
| `scene.blend` | `scene.export_blend` |
| `scene.blend_import` | `scene.load` |
| `scene.build` | `scene.recipe` |
| `scene.check` | `scene.validate` |
| `scene.create` | `scene.new` |
| `scene.doc` | `scene.get` |
| `scene.document` | `scene.get` |
| `scene.grab` | `scene.capture` |
| `scene.info` | `scene.stats` |
| `scene.merge` | `scene.import` |
| `scene.open` | `scene.load` |
| `scene.read_blend` | `scene.capture` |
| `scene.recipe.build` | `scene.recipe` |
| `scene.replace` | `scene.set` |
| `scene.summary` | `scene.stats` |
| `scene.sync` | `scene.capture` |
| `schema` | `system.schema` |
| `script` | `script.run` |
| `task.list` | `job.list` |
| `undo` | `session.undo` |
| `video.export` | `video.encode` |
| `video.meta` | `video.info` |
| `video.render` | `video.encode` |

## `animation.*`

### `animation.driver`

| argument | meaning |
|---|---|
| `object` | name |
| `path` | channel |
| `expression` | math expression |
| `frame` | optional frame for an immediate value |

### `animation.list`

_No declared arguments: it reads the session scene as-is._

### `animation.sample`

| argument | meaning |
|---|---|
| `frame` | float |
| `objects` | optional name filter |

## `camera.*`

### `camera.add`

| argument | meaning |
|---|---|
| `name` | camera name |
| `lens` | mm or preset name |
| `location` | [x,y,z] |
| `look_at` | object or point |
| `dof` | bool |
| `aperture_fstop` | number |

### `camera.frame`

| argument | meaning |
|---|---|
| `object` | target object(s) |
| `lens` | mm |
| `margin` | framing margin |
| `resolution` | [w,h] |

### `camera.list`

_No declared arguments: it reads the session scene as-is._

### `camera.move`

| argument | meaning |
|---|---|
| `camera` | name |
| `move` | push_in|orbit|crane_up|... |
| `seconds` | duration |
| `target` | look-at object |

### `camera.set`

| argument | meaning |
|---|---|
| `camera` | name |
| `active` | make it the render camera (bool) |
| `lens` | mm |
| `dof` | bool |
| `aperture_fstop` | number |

## `job.*`

### `job.cancel`

| argument | meaning |
|---|---|
| `id` | job id |

### `job.list`

_No declared arguments: it reads the session scene as-is._

### `job.status`

| argument | meaning |
|---|---|
| `id` | job id |

### `job.wait`

| argument | meaning |
|---|---|
| `id` | job id |
| `timeout` | seconds |

## `keyframe.*`

### `keyframe.set`

| argument | meaning |
|---|---|
| `object` | name |
| `path` | channel e.g. location[0] |
| `frame` | int |
| `value` | number |
| `interpolation` | bezier|linear|ease|... |

## `light.*`

### `light.add`

| argument | meaning |
|---|---|
| `name` | light name |
| `type` | sun|point|spot|area |
| `energy` | watts |
| `color` | #rrggbb |
| `location` | [x,y,z] |
| `size` | area size |

### `light.list`

_No declared arguments: it reads the session scene as-is._

### `light.rig`

| argument | meaning |
|---|---|
| `rig` | studio|three_point|daylight|night|sun_and_sky |
| `intensity` | multiplier |
| `distance` | metres |

## `material.*`

### `material.add`

| argument | meaning |
|---|---|
| `name` | material name |
| `preset` | base preset |
| `base_color` | #rrggbb or [r,g,b] |
| `roughness` | 0..1 |
| `metallic` | 0..1 |
| `emission_strength` | watts |
| `textures` | slot dicts |

### `material.list`

| argument | meaning |
|---|---|
| `detail` | include full specs (bool) |

### `material.set`

| argument | meaning |
|---|---|
| `object` | name |
| `material` | material name |

### `material.texture`

| argument | meaning |
|---|---|
| `material` | name |
| `slot` | base_color|roughness|bump|... |
| `texture` | procedural texture document |

## `object.*`

### `object.add`

| argument | meaning |
|---|---|
| `name` | object name |
| `kind` | mesh|light|camera|empty |
| `primitive` | primitive name |
| `params` | primitive kwargs |
| `location` | [x,y,z] |
| `rotation_euler` | [rx,ry,rz] radians |
| `scale` | [sx,sy,sz] |
| `material` | material name |
| `mesh` | inline {verts, faces} document |
| `physics` | physics dict |

### `object.duplicate`

| argument | meaning |
|---|---|
| `object` | source |
| `name` | new name |
| `offset` | [dx,dy,dz] |
| `count` | instances |

### `object.find`

| argument | meaning |
|---|---|
| `query` | substring match on name/material/primitive |

### `object.get`

| argument | meaning |
|---|---|
| `name` | object name |

### `object.hide`

| argument | meaning |
|---|---|
| `object` | name |
| `hidden` | bool |
| `render_only` | bool |

### `object.list`

| argument | meaning |
|---|---|
| `kind` | filter by kind |

### `object.look_at`

| argument | meaning |
|---|---|
| `object` | name |
| `target` | object name or [x,y,z] |
| `up` | [0,0,1] |

### `object.move`

| argument | meaning |
|---|---|
| `object` | name |
| `to` | [x,y,z] |
| `by` | [dx,dy,dz] |
| `frames` | interpolate over N frames |

### `object.parent`

| argument | meaning |
|---|---|
| `object` | child |
| `parent` | parent name |

### `object.primitive`

| argument | meaning |
|---|---|
| `name` | object name |
| `primitive` | shape |
| `params` | kwargs |

### `object.remove`

| argument | meaning |
|---|---|
| `name` | object name |
| `cascade` | also delete children (bool) |

### `object.set`

| argument | meaning |
|---|---|
| `object` | name |
| `path` | property path |
| `value` | new value |

## `physics.*`

### `physics.particles`

| argument | meaning |
|---|---|
| `emitter` | object |
| `count` | int |
| `lifetime` | frames |
| `velocity` | [vx,vz,vz] |
| `spread` | number |

### `physics.simulate`

| argument | meaning |
|---|---|
| `frames` | frame list or 'all' |
| `substeps` | solver substeps |
| `gravity` | m/s^2 |
| `apply` | write f-curves into the scene (bool) |
| `seed` | rng seed |

## `post.*`

### `post.process`

| argument | meaning |
|---|---|
| `path` | input image |
| `out` | output path |
| `stages` | post stage list or dict |
| `view` | view transform |

## `render.*`

### `render.animation`

| argument | meaning |
|---|---|
| `frames` | list or 'all' |
| `profile` | render profile |
| `codec` | mp4|webm|mkv|png_seq |
| `out_dir` | directory |
| `encode` | produce a video (bool) |
| `wait` | bool |
| `fps` | number |

### `render.preview`

| argument | meaning |
|---|---|
| `frame` | int |
| `width` | px |
| `height` | px |
| `backend` | backend name (default: preview -- fast, CPU-only) |

### `render.still`

| argument | meaning |
|---|---|
| `frame` | int |
| `profile` | preview|draft|balanced|high|cinema |
| `backend` | blender|preview |
| `out` | path |
| `width` | px |
| `height` | px |
| `samples` | int |
| `camera` | name |
| `wait` | block until done (bool) |

### `render.thumbnail`

| argument | meaning |
|---|---|
| `frame` | int |
| `size` | [w,h] |
| `out` | path |

## `scene.*`

### `scene.apply`

| argument | meaning |
|---|---|
| `ops` | list of operations |
| `stop_on_error` | abort batch on first error |

### `scene.capture`

| argument | meaning |
|---|---|
| `geometry` | bool: bake evaluated meshes (default true) |
| `animation` | bool: bake motion to f-curves (default true) |
| `max_verts` | skip meshes larger than this many vertices |
| `only` | object names to capture (e.g. the Blender selection) |
| `save` | also write the captured document to this path |

### `scene.export_blend`

| argument | meaning |
|---|---|
| `path` | destination .blend |

### `scene.get`

| argument | meaning |
|---|---|
| `embed_geometry` | include vertex blobs (bool) |
| `compact` | minify (bool) |

### `scene.import`

| argument | meaning |
|---|---|
| `source` | scene document (dict, JSON text, or path) |
| `mode` | replace (default) or merge into the current scene |

### `scene.load`

| argument | meaning |
|---|---|
| `path` | file path (.json/.ksn1/.blend) |
| `open` | bool: actually open a .blend in Blender (replaces the open file) |

### `scene.new`

| argument | meaning |
|---|---|
| `name` | scene name |
| `recipe` | optional recipe to build from |
| `profile` | render profile |
| `recipe_args` | kwargs for the recipe |

### `scene.recipe`

| argument | meaning |
|---|---|
| `recipe` | recipe name |
| `name` | scene name (defaults to the recipe's) |
| `profile` | render profile |

### `scene.save`

| argument | meaning |
|---|---|
| `path` | file path |
| `format` | json|ksn1|blend |

### `scene.set`

| argument | meaning |
|---|---|
| `scene` | a complete SceneSpec document |

### `scene.stats`

_No declared arguments: it reads the session scene as-is._

### `scene.validate`

| argument | meaning |
|---|---|
| `strict` | raise instead of returning problems |

## `script.*`

### `script.run`

| argument | meaning |
|---|---|
| `text` | command script |
| `stop_on_error` | bool |

## `session.*`

### `session.history`

| argument | meaning |
|---|---|
| `limit` | max events |

### `session.redo`

_No declared arguments: it reads the session scene as-is._

### `session.undo`

_No declared arguments: it reads the session scene as-is._

## `stream.*`

### `stream.plan`

| argument | meaning |
|---|---|
| `profile` | preview|draft|balanced|high|cinema |
| `samples` | int |
| `pixels` | override pixel count |

### `stream.stats`

_No declared arguments: it reads the session scene as-is._

## `system.*`

### `system.capabilities`

| argument | meaning |
|---|---|
| `schema` | include the full scene schema (bool) |
| `live` | include measured machine facts (bool) |

### `system.doctor`

_No declared arguments: it reads the session scene as-is._

### `system.machine`

_No declared arguments: it reads the session scene as-is._

### `system.ping`

| argument | meaning |
|---|---|
| `echo` | any value to round-trip |

### `system.schema`

_No declared arguments: it reads the session scene as-is._

### `system.sessions`

_No declared arguments: it reads the session scene as-is._

## `video.*`

### `video.encode`

| argument | meaning |
|---|---|
| `frames` | directory or file list |
| `out` | output path |
| `codec` | mp4|webm|mkv|mov|avi|png_seq |
| `fps` | number |
| `audio` | optional audio file |
| `resolution` | [w,h] |

### `video.info`

| argument | meaning |
|---|---|
| `path` | clip or frame directory |

### `video.probe`

_No declared arguments: it reads the session scene as-is._

## Scene ops (`scene.apply`)

`scene.apply` runs a list of ops as **one transaction** with one undo step:

```json
{
 "cmd": "scene.apply",
 "args": {
  "ops": [
   {
    "op": "add_object",
    "name": "puck",
    "primitive": "cylinder",
    "params": {
     "radius": 0.5
    }
   },
   {
    "op": "set_material",
    "object": "puck",
    "material": "chrome"
   },
   {
    "op": "move",
    "object": "puck",
    "to": [
     0,
     0,
     0.05
    ]
   }
  ]
 }
}
```

Op names: `add_material`, `add_object`, `add_primitive`, `bake_geometry`, `camera_add`, `clear`, `collection_add`, `duplicate`, `hide`, `keyframe`, `lights`, `look_at`, `move`, `parent`, `remove_object`, `rename`, `rotate`, `scale`, `set`, `set_material`, `set_memory`, `set_pipeline`, `set_render`, `set_texture`, `set_visible`, `set_world`

## Catalogue

### `backends` (2)

`blender`, `preview`

### `camera_moves` (15)

`crane_down`, `crane_up`, `crash_zoom`, `dutch_reveal`, `handheld`, `orbit_left`, `orbit_right`, `pan_left`, `pan_right`, `pull_out`, `push_in`, `static`, `tilt_up`, `tracking`, `whip`

### `lenses`

```json
{
 "wide_14": 14.0,
 "wide_16": 16.0,
 "wide_20": 20.0,
 "wide_24": 24.0,
 "reportage_28": 28.0,
 "standard_35": 35.0,
 "nifty_50": 50.0,
 "portrait_85": 85.0,
 "short_tele_100": 100.0,
 "tele_135": 135.0,
 "tele_200": 200.0,
 "super_tele_300": 300.0,
 "anamorphic_40": 40.0,
 "macro_105": 105.0
}
```

### `light_rigs` (7)

`daylight`, `dramatic`, `night`, `product`, `studio`, `sun_and_sky`, `three_point`

### `materials` (32)

`aluminium`, `asphalt`, `brass`, `brushed_steel`, `carbon`, `chrome`, `clay`, `concrete`, `copper`, `emissive_neon`, `emissive_sun`, `emissive_warm`, `fabric`, `glass`, `gold`, `granite`, `grass`, `iron_rust`, `leather`, `marble`, `obsidian`, `painted_car`, `paper`, `plaster`, `plastic_matte`, `rubber`, `sand`, `skin`, `snow`, `water`, `wood_oak`, `wood_walnut`

### `ops` (26)

`add_object`, `remove_object`, `rename`, `set`, `move`, `rotate`, `scale`, `look_at`, `set_material`, `add_material`, `set_texture`, `add_primitive`, `duplicate`, `hide`, `set_visible`, `parent`, `collection_add`, `keyframe`, `set_world`, `set_render`, `set_memory`, `set_pipeline`, `clear`, `lights`, `camera_add`, `bake_geometry`

### `post_stages` (13)

`aberration`, `bloom`, `contrast`, `denoise`, `exposure`, `grade`, `grain`, `lut`, `saturation`, `sharpen`, `tonemap`, `upscale`, `vignette`

### `primitives` (16)

`capsule`, `cone`, `cube`, `cylinder`, `disc`, `grid`, `ico_sphere`, `lathe`, `line_box`, `plane`, `sphere`, `spiral_stairs`, `stairs`, `torus`, `torus_knot`, `uv_sphere`

### `procedural_generators` (14)

`brick`, `checker`, `clouds`, `constant`, `gradient`, `marble`, `musgrave`, `noise`, `perlin`, `ramp`, `stucci`, `voronoi`, `wood`, `worley`

### `render_profiles` (5)

`balanced`, `cinema`, `draft`, `high`, `preview`

### `scene_recipes` (5)

`material_study`, `physics_drop`, `product_turntable`, `sci_corridor`, `terrain_flyover`

### `video_codecs` (10)

`avi`, `exr_seq`, `h264`, `mkv`, `mov`, `mp4`, `mp4_lossless`, `png_seq`, `webm`, `webm_vp8`

### `world_presets` (10)

`blue_hour`, `cyberpunk`, `fog_morning`, `golden_hour`, `gradient_dusk`, `midday`, `night_moon`, `overcast`, `studio_soft`, `studio_void`

## Fixed vocabulary

- Render profiles: `balanced`, `cinema`, `draft`, `high`, `preview`
- Recipes: `material_study`, `physics_drop`, `product_turntable`, `sci_corridor`, `terrain_flyover`
- Post stages: `denoise`, `bloom`, `tonemap`, `grade`, `lut`, `sharpen`, `vignette`, `grain`, `aberration`, `upscale`, `exposure`, `saturation`, `contrast`

## Errors

| code | meaning | what to do |
|---|---|---|
| `validation_error` | a value is outside its type/range/enum | read `detail`: it lists the legal values |
| `unknown_object` | an object/material/camera name does not exist | `object.list`, or `object.find` |
| `unknown_command` | the command name is not registered | `system.capabilities` returns every name |
| `backend_unavailable` | that engine/device is not usable here | `system.doctor`, or fall back to `backend: preview` |
| `memory_budget_exceeded` | the frame would not fit in RAM/VRAM | `hint` names the levers: profile, resolution, streaming |
| `job_cancelled` | a job was cancelled by the caller or by ESC | re-issue with a smaller profile |
| `job_failed` | rendering/encoding failed mid-run | read `detail.warnings`, check `out_dir` permissions |
| `native_extension_error` | the optional C kernels are missing | run `./build.sh` (the numpy path is used instead) |

Array fields (`mesh.verts`, `mesh.faces`, `mesh.uvs`, ...) use a compact transport form so a million-triangle scene stays transferable:

```json
{"__ndarray__": "<base64 of zlib-compressed bytes>", "dtype": "f4", "shape": [1922, 3], "zlib": true}
```

Decode with `numpy.frombuffer(zlib.decompress(base64.b64decode(b), dtype=np.float32).reshape(shape)`; `SceneSpec.from_dict` does it for you, and `scene.save(fmt="json")` round-trips either way.
