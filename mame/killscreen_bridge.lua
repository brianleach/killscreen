-- Killscreen MAME bridge (MAME 0.289 Lua API).
-- Loaded with -autoboot_script. Reads commands from a request FIFO and writes
-- replies to a response FIFO. Blocking on the request FIFO freezes emulation,
-- which gives lockstep control: nothing advances until Python asks for frames.

local config_path = assert(
  os.getenv("KILLSCREEN_BRIDGE_CONFIG"),
  "KILLSCREEN_BRIDGE_CONFIG is not set"
)
local config = assert(dofile(config_path), "failed to load bridge config")

local machine = manager.machine
local screen = assert(machine.screens[config.screen or ":screen"], "no screen device")
local cpu = assert(machine.devices[config.cpu or ":maincpu"], "no main CPU device")
local space = assert(cpu.spaces[config.space or "program"], "no CPU address space")

local inputs = {}
for token, spec in pairs(config.inputs or {}) do
  local port = assert(machine.ioport.ports[spec.port], "no ioport " .. spec.port)
  local field = assert(port.fields[spec.field], "no ioport field " .. spec.field)
  inputs[token] = field
end

-- Trackball and dial axes. The bridge keeps each axis's position and turns it a little
-- before every frame, so a held action rolls at a steady speed.
local axes = {}
for token, spec in pairs(config.axes or {}) do
  local port = assert(machine.ioport.ports[spec.port], "no ioport " .. spec.port)
  local field = assert(port.fields[spec.field], "no ioport field " .. spec.field)
  -- A field that springs back to a centre (centerdelta) is a stick or a pedal, not a ball.
  assert(field.is_analog and not field.centerdelta, spec.field .. " is not a trackball or dial")
  axes[token] = { field = field, position = field.defvalue, turn = 0 }
  field:set_value(field.defvalue)
end

local req = assert(io.open(config.req_fifo, "r"))
local resp = assert(io.open(config.resp_fifo, "w"))
resp:setvbuf("no")

local function reply(header, payload)
  resp:write(header, "\n")
  if payload then resp:write(payload) end
  resp:flush()
end

local function read_ram(spec)
  local values = {}
  if spec and spec ~= "" and spec ~= "-" then
    for addr_s, size_s in spec:gmatch("([0-9a-fA-F]+):([124])") do
      local addr = tonumber(addr_s, 16)
      local size = tonumber(size_s)
      local v
      if size == 1 then
        v = space:read_u8(addr)
      elseif size == 2 then
        v = space:read_u16(addr)
      else
        v = space:read_u32(addr)
      end
      values[#values + 1] = tostring(v)
    end
  end
  return table.concat(values, ",")
end

local function read_range(spec)
  -- spec: "addr_hex:len_hex" or "-". Returns a hex string (2 chars per byte).
  if not spec or spec == "-" or spec == "" then
    return "-"
  end
  local addr_s, len_s = spec:match("^([0-9a-fA-F]+):([0-9a-fA-F]+)$")
  if not addr_s then
    return "-"
  end
  local addr = tonumber(addr_s, 16)
  local len = tonumber(len_s, 16)
  local out = {}
  for i = 0, len - 1 do
    out[#out + 1] = string.format("%02x", space:read_u8(addr + i))
  end
  return table.concat(out)
end

local function apply_action(action)
  for _, field in pairs(inputs) do
    field:clear_value()
  end
  for _, axis in pairs(axes) do
    axis.turn = 0
  end
  if action and action ~= "" and action ~= "noop" then
    for token in action:gmatch("[^+]+") do
      local name, turn = token:match("^(.+):(-?%d+)$")
      if name then
        local axis = assert(axes[name], "unknown axis: " .. name)
        axis.turn = tonumber(turn)
      else
        local field = assert(inputs[token], "unknown input token: " .. token)
        field:set_value(1)
      end
    end
  end
end

-- machine:load only schedules the load; this says when it has happened.
local loaded = false
local load_subscription = emu.add_machine_post_load_notifier(function() loaded = true end)

local function advance(frames)
  for _ = 1, frames do
    for _, axis in pairs(axes) do
      local low, high = axis.field.minvalue, axis.field.maxvalue
      axis.position = (axis.position + axis.turn - low) % (high - low + 1) + low
      axis.field:set_value(axis.position)
    end
    emu.wait_next_frame()
  end
end

-- soft_reset re-runs this script (autoboot runs from the machine reset
-- callback), so every instance settles the machine before announcing READY.
advance(config.reset_frames or 0)
reply(string.format("READY %d %d", screen.width, screen.height))

while true do
  local line = req:read("*l")
  if not line then
    -- The Python side is gone. Without this, MAME would free-run unthrottled.
    machine:exit()
    break
  end
  local cmd, rest = line:match("^(%S+)%s*(.*)$")
  if cmd == "PING" then
    reply("PONG")
  elseif cmd == "INFO" then
    local rot, flipx, flipy = screen:orientation()
    reply(string.format(
      "OK %d %d %d %s %s", screen.width, screen.height, rot,
      tostring(flipx), tostring(flipy)
    ))
  elseif cmd == "READ" then
    reply("OK " .. read_ram(rest))
  elseif cmd == "WRITE" then
    -- WRITE <addr>:<byte>,... in hex. Runs between frames, so it adds none. A line with
    -- anything else in it writes nothing: a pair read out of a bad line would be a wrong byte.
    if rest ~= "" and ((rest .. ","):gsub("%x+:%x%x?,", "")) ~= "" then
      reply("ERR bad WRITE " .. rest)
    else
      for addr_s, value_s in rest:gmatch("(%x+):(%x+)") do
        space:write_u8(tonumber(addr_s, 16), tonumber(value_s, 16))
      end
      reply("OK")
    end
  elseif cmd == "HELD" then
    local held = {}
    for token, field in pairs(inputs) do
      if (field.port:read() ~ field.defvalue) & field.mask ~= 0 then
        held[#held + 1] = token
      end
    end
    reply("OK " .. table.concat(held, " "))
  elseif cmd == "STEP" then
    -- STEP <action> <frames> <reads or -> <range addr:len or -> <pixels 0|1>
    local action, frames_s, spec, range_spec, want_pixels = rest:match(
      "^(%S+)%s+(%d+)%s+(%S+)%s+(%S+)%s+(%d)$"
    )
    if not action then
      -- Legacy 3-field form: STEP <action> <frames> <reads>
      action, frames_s, spec = rest:match("^(%S+)%s+(%d+)%s*(.-)$")
      range_spec, want_pixels = "-", "1"
    end
    assert(action, "bad STEP: " .. rest)
    apply_action(action)
    advance(tonumber(frames_s))
    local vals = read_ram(spec)
    local rng = read_range(range_spec)
    if vals == "" then vals = "-" end
    local pixels = nil
    if want_pixels == "1" then
      pixels = screen:pixels()
    end
    reply(string.format("OK %s %d %d %s", vals, screen.width, screen.height, rng), pixels)
  elseif cmd == "SAVE" then
    -- Taken at the next frame boundary, so saving adds no frames of its own.
    machine:save(rest)
    -- Axis positions are not in MAME's state, and a load has to put them back or the game
    -- would see the ball jump. A file keeps them through a reset, which restarts this script.
    if next(axes) then
      local out = assert(io.open(rest .. ".axes", "w"))
      for token, axis in pairs(axes) do
        out:write(token, " ", axis.position, "\n")
      end
      out:close()
    end
    reply("OK")
  elseif cmd == "LOAD" then
    local positions = {}
    local saved = next(axes) and io.open(rest .. ".axes", "r")
    if saved then
      for line in saved:lines() do
        local token, position = line:match("^(%S+) (%d+)$")
        positions[token] = tonumber(position)
      end
      saved:close()
    end
    if next(axes) and not next(positions) then
      reply("ERR no trackball position next to the state")
    else
      loaded = false
      machine:load(rest)
      for _ = 1, 10 do
        for token, position in pairs(positions) do
          axes[token].position = position
        end
        advance(1)
        if loaded then break end
      end
      reply(loaded and "OK" or "ERR state did not load")
    end
  elseif cmd == "RESET" then
    -- The restarted script instance sends READY once the reset settles.
    machine:soft_reset()
    break
  elseif cmd == "QUIT" then
    reply("OK")
    machine:exit()
    break
  else
    reply("ERR unknown command " .. tostring(cmd))
  end
end
