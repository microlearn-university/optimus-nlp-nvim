-- :OptimusPlay: run the capstone model you trained on strings you type, and
-- see its prediction for each character next to the right answer, plus the
-- attention map behind it.
--
-- python/optimus_play.py trains the model from your working copy (same data
-- and seeds as the test), caches the weights, and then answers one JSON
-- request per line. The process stays up between prompts; editing the
-- exercise restarts it, and it retrains only if the file actually changed.

local env      = require('optimus.env')
local progress = require('optimus.progress')

local M = {}

local CAPSTONE_ID = '09_capstone_letter_counting'

local state = {
  job      = nil,
  working  = nil,   -- working copy the running server was started from
  mtime    = nil,   -- its mtime at start
  ready    = false,
  info     = nil,   -- the server's "ready" message
  pending  = nil,   -- callback for the in-flight request
  partial  = '',    -- unterminated stdout data
  stderr   = {},
  on_ready = {},
  last     = nil,   -- last string played
  buf      = nil,
  win      = nil,
}

local function server_path()
  local info = debug.getinfo(1, 'S')
  -- source is "@/path/to/lua/optimus/play.lua" — go up three levels
  return vim.fn.fnamemodify(info.source:sub(2), ':h:h:h') .. '/python/optimus_play.py'
end

local function cache_dir()
  return vim.fn.stdpath('data') .. '/optimus-nvim/play'
end

-- ── Server ────────────────────────────────────────────────────────────────────

local function stop()
  if state.job then pcall(vim.fn.jobstop, state.job) end
  state.job, state.ready, state.info, state.pending = nil, false, nil, nil
  state.partial, state.stderr, state.on_ready = '', {}, {}
end

local function handle(msg)
  if msg.type == 'status' then
    vim.notify('[optimus] ' .. msg.message, vim.log.levels.INFO)
  elseif msg.type == 'ready' then
    state.ready, state.info = true, msg
    if not msg.cached then
      vim.notify(string.format('[optimus] model trained: %.0f%% dev accuracy', msg.dev_accuracy * 100),
        vim.log.levels.INFO)
    end
    local waiters = state.on_ready
    state.on_ready = {}
    for _, cb in ipairs(waiters) do cb() end
  elseif msg.type == 'fatal' then
    local trace = table.concat(msg.trace or {}, '\n')
    vim.notify('[optimus] could not load or train your capstone model: ' .. msg.error .. '\n' .. trace,
      vim.log.levels.ERROR)
    stop()
  elseif state.pending then
    local cb = state.pending
    state.pending = nil
    cb(msg)
  end
end

local function on_stdout(_, data)
  -- data is split on newlines; the last element is the (possibly empty)
  -- start of the next line.
  data[1] = state.partial .. data[1]
  state.partial = table.remove(data)
  for _, line in ipairs(data) do
    if line ~= '' then
      local ok, msg = pcall(vim.json.decode, line)
      if ok and type(msg) == 'table' then
        vim.schedule(function() handle(msg) end)
      end
    end
  end
end

local function start(python, working)
  local waiters = state.on_ready
  stop()
  state.on_ready = waiters
  state.working, state.mtime = working, vim.fn.getftime(working)
  local job
  job = vim.fn.jobstart({ python, server_path(), working, cache_dir() }, {
    on_stdout = on_stdout,
    on_stderr = function(_, data)
      for _, l in ipairs(data) do
        if l ~= '' then table.insert(state.stderr, l) end
      end
      while #state.stderr > 20 do table.remove(state.stderr, 1) end
    end,
    on_exit = function(_, code)
      vim.schedule(function()
        if state.job ~= job then return end
        if code ~= 0 and code ~= 143 then
          vim.notify('[optimus] play server exited (' .. code .. '):\n'
            .. table.concat(state.stderr, '\n', math.max(1, #state.stderr - 5)), vim.log.levels.ERROR)
        end
        stop()
      end)
    end,
  })
  if job <= 0 then
    vim.notify('[optimus] could not start ' .. python, vim.log.levels.ERROR)
    return
  end
  state.job = job
end

-- Call cb once a server for `working` is ready, starting one if needed.
local function when_ready(working, cb)
  if state.job and (state.working ~= working or state.mtime ~= vim.fn.getftime(working)) then
    stop()
  end
  if state.ready then return cb() end
  table.insert(state.on_ready, cb)
  if state.job then return end
  vim.notify('[optimus] loading your capstone model…', vim.log.levels.INFO)
  env.ensure(function(ok, python, err)
    if not ok then
      state.on_ready = {}
      vim.notify('[optimus] cannot start play — ' .. (err or 'no usable python3 found'), vim.log.levels.ERROR)
      return
    end
    start(python, working)
  end)
end

local function request(text, cb)
  if not state.ready then return end
  if state.pending then
    vim.notify('[optimus] still working on the last string', vim.log.levels.WARN)
    return
  end
  state.pending = cb
  vim.fn.chansend(state.job, vim.json.encode({ text = text }) .. '\n')
end

-- ── Rendering ─────────────────────────────────────────────────────────────────

-- Lines are built from {text, hl} segments so highlights land on the right
-- byte ranges even with multi-byte glyphs in the line.
local function add(lines, marks, segs)
  local parts, col = {}, 0
  for _, seg in ipairs(segs) do
    local text, hl = seg[1], seg[2]
    table.insert(parts, text)
    if hl then table.insert(marks, { #lines, col, col + #text, hl }) end
    col = col + #text
  end
  table.insert(lines, table.concat(parts))
end

local SHADES = { { 0.5, '█' }, { 0.3, '▓' }, { 0.15, '▒' }, { 0.05, '░' } }

local function shade(w)
  for _, s in ipairs(SHADES) do
    if w >= s[1] then return s[2] end
  end
  return '·'
end

-- Right-align in 3 columns by display width (string.format pads by bytes,
-- and the shade glyphs are 3 bytes each).
local function cell(s)
  s = tostring(s)
  return string.rep(' ', 3 - vim.fn.strdisplaywidth(s)) .. s
end

local function render_result(r, lines, marks)
  local chars = { { '  input  ', 'Comment' } }
  local model = { { '  model  ', 'Comment' } }
  local gold  = { { '  answer ', 'Comment' } }
  local conf  = { { '  conf % ', 'Comment' } }
  local right = 0
  for i, c in ipairs(r.chars) do
    local ok = r.pred[i] == r.gold[i]
    if ok then right = right + 1 end
    table.insert(chars, { cell(c), 'OptimusTitle' })
    table.insert(model, { cell(r.pred[i]), ok and 'OptimusSuccess' or 'OptimusError' })
    table.insert(gold,  { cell(r.gold[i]) })
    table.insert(conf,  { cell(math.min(99, math.floor(r.conf[i] * 100))), 'Comment' })
  end
  add(lines, marks, chars)
  add(lines, marks, model)
  add(lines, marks, gold)
  add(lines, marks, conf)
  add(lines, marks, {})
  add(lines, marks, { { string.format('  %d / %d right', right, #r.chars),
    right == #r.chars and 'OptimusSuccess' or 'OptimusError' } })

  for l, attn in ipairs(r.attn) do
    add(lines, marks, {})
    add(lines, marks, { { #r.attn > 1 and ('  attention, layer ' .. l) or '  attention', 'OptimusTitle' } })
    add(lines, marks, { { '  row = the position predicting, column = where it looks', 'Comment' } })
    add(lines, marks, { { '  blue = the same letter as the row', 'Comment' } })
    local header = { { '         ' } }
    for _, c in ipairs(r.chars) do table.insert(header, { cell(c), 'Comment' }) end
    add(lines, marks, header)
    for i, row in ipairs(attn) do
      local segs = { { '      ' }, { cell(r.chars[i]), 'Comment' } }
      for j, w in ipairs(row) do
        table.insert(segs, { cell(shade(w)), r.chars[j] == r.chars[i] and 'OptimusBorder' or nil })
      end
      add(lines, marks, segs)
    end
    add(lines, marks, { { '  █ ≥50%  ▓ ≥30%  ▒ ≥15%  ░ ≥5%  · <5%', 'Comment' } })
  end
end

local function add_wrapped(lines, marks, text, hl)
  local line = ''
  for _, w in ipairs(vim.split(text, ' ')) do
    if #line + #w + 1 > 58 and line ~= '' then
      add(lines, marks, { { '  ' .. line, hl } })
      line = w
    else
      line = line == '' and w or (line .. ' ' .. w)
    end
  end
  if line ~= '' then add(lines, marks, { { '  ' .. line, hl } }) end
end

local function render_error(r, lines, marks)
  add_wrapped(lines, marks, r.error, 'OptimusError')
  if r.explain then
    add(lines, marks, {})
    add_wrapped(lines, marks, r.explain)
  end
end

local function close()
  if state.win and vim.api.nvim_win_is_valid(state.win) then
    vim.api.nvim_win_close(state.win, true)
  end
  state.win, state.buf = nil, nil
end

local prompt  -- forward declaration

local function random_string()
  local alphabet = state.info.alphabet
  local out = {}
  for i = 1, state.info.num_positions do
    local k = math.random(#alphabet)
    out[i] = alphabet:sub(k, k)
  end
  return table.concat(out)
end

local function play(text)
  state.last = text
  request(text, function(r)
    local lines, marks = {}, {}
    add(lines, marks, {})
    add(lines, marks, { { '  🤖 ' .. vim.inspect(text), 'OptimusTitle' },
      { string.format('   dev accuracy %.0f%%', state.info.dev_accuracy * 100), 'Comment' } })
    add(lines, marks, {})
    if r.type == 'result' then
      render_result(r, lines, marks)
    else
      render_error(r, lines, marks)
    end
    add(lines, marks, {})
    add(lines, marks, { { '  i new string   r random   q close', 'Comment' } })
    add(lines, marks, {})

    local width = 0
    for _, l in ipairs(lines) do width = math.max(width, vim.fn.strdisplaywidth(l)) end
    width = width + 2

    if not (state.buf and vim.api.nvim_buf_is_valid(state.buf)) then
      state.buf = vim.api.nvim_create_buf(false, true)
      vim.bo[state.buf].bufhidden = 'wipe'
      local o = { buffer = state.buf, nowait = true, silent = true }
      vim.keymap.set('n', 'i',     function() prompt() end, o)
      vim.keymap.set('n', '<CR>',  function() prompt() end, o)
      vim.keymap.set('n', 'r',     function() play(random_string()) end, o)
      vim.keymap.set('n', 'q',     close, o)
      vim.keymap.set('n', '<Esc>', close, o)
    end
    vim.bo[state.buf].modifiable = true
    vim.api.nvim_buf_set_lines(state.buf, 0, -1, false, lines)
    vim.bo[state.buf].modifiable = false

    local ns = vim.api.nvim_create_namespace('optimus_play')
    vim.api.nvim_buf_clear_namespace(state.buf, ns, 0, -1)
    for _, m in ipairs(marks) do
      vim.api.nvim_buf_set_extmark(state.buf, ns, m[1], m[2], { end_col = m[3], hl_group = m[4] })
    end

    local cfg = {
      relative  = 'editor',
      width     = width,
      height    = #lines,
      row       = math.max(0, math.floor((vim.o.lines - #lines) / 2) - 1),
      col       = math.max(0, math.floor((vim.o.columns - width) / 2)),
      style     = 'minimal',
      border    = 'rounded',
      title     = ' Optimus Play ',
      title_pos = 'center',
    }
    if state.win and vim.api.nvim_win_is_valid(state.win) then
      vim.api.nvim_win_set_config(state.win, cfg)
    else
      state.win = vim.api.nvim_open_win(state.buf, true, cfg)
      vim.wo[state.win].winhl = 'Normal:OptimusFloat,FloatBorder:OptimusBorder,FloatTitle:OptimusTitle'
    end
    vim.api.nvim_set_current_win(state.win)
  end)
end

prompt = function()
  local hint = string.format('letters %s, up to %d (try breaking it): ',
    state.info.alphabet:sub(1, 1) .. '-' .. state.info.alphabet:sub(-1), state.info.num_positions)
  vim.ui.input({ prompt = hint, default = state.last or random_string() }, function(text)
    if text then play(text) end
  end)
end

-- ── Public API ────────────────────────────────────────────────────────────────

-- `source` is the capstone's original .py, used to find the working copy.
function M.open(source)
  if not progress.is_complete(CAPSTONE_ID) then
    vim.notify('[optimus] :OptimusPlay unlocks once exercise 9 passes', vim.log.levels.WARN)
    return
  end
  local working = progress.working_file(CAPSTONE_ID, source)
  when_ready(working, prompt)
end

return M
