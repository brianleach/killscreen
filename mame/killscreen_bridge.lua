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
  if spec and spec ~= "" then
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

local function apply_action(action)
  for _, field in pairs(inputs) do
    field:clear_value()
  end
  if action and action ~= "" and action ~= "noop" then
    for token in action:gmatch("[^+]+") do
      local field = assert(inputs[token], "unknown input token: " .. token)
      field:set_value(1)
    end
  end
end

local function advance(frames)
  for _ = 1, frames do
    emu.wait_next_frame()
  end
end

-- soft_reset re-runs this script (autoboot runs from the machine reset
-- callback), so every instance settles the machine before announcing READY.
advance(config.reset_frames or 0)
reply(string.format("READY %d %d", screen.width, screen.height))

while true do
  local line = req:read("*l")
  if not line then break end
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
  elseif cmd == "STEP" then
    local action, frames_s, spec = rest:match("^(%S+)%s+(%d+)%s*(.-)$")
    assert(action, "bad STEP: " .. rest)
    apply_action(action)
    advance(tonumber(frames_s))
    local vals = read_ram(spec)
    local pixels = screen:pixels()
    if vals == "" then vals = "-" end
    reply(string.format("OK %s %d %d", vals, screen.width, screen.height), pixels)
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
