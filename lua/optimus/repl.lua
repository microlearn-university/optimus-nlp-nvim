-- An IPython REPL in a terminal split, running against the same Python
-- environment exercises are checked against (see optimus.env) — a scratch
-- space for poking at tensors without leaving Neovim.

local env = require('optimus.env')

local M = {}

local state = {
  buf    = nil,
  win    = nil,
  source = nil,  -- exercise source the open REPL was loaded with
}

-- python/optimus_repl.py loads an exercise's provided code and tests (not the
-- parts the user writes) into the REPL namespace.
local function bootstrap_path()
  local info = debug.getinfo(1, 'S')
  -- source is "@/path/to/lua/optimus/repl.lua" — go up three levels
  return vim.fn.fnamemodify(info.source:sub(2), ':h:h:h') .. '/python/optimus_repl.py'
end

local function run(cmd, on_done)
  local job_id = vim.fn.jobstart(cmd, {
    on_exit = function(_, code) vim.schedule(function() on_done(code) end) end,
  })
  if job_id <= 0 then vim.schedule(function() on_done(-1) end) end
end

local function has_ipython(python, on_done)
  run({ python, '-c', 'import IPython' }, function(code) on_done(code == 0) end)
end

local function install_ipython(python, on_done)
  vim.notify('[optimus] installing IPython into the isolated environment — this happens once…', vim.log.levels.INFO)
  run({ python, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', 'ipython' }, function(code)
    on_done(code == 0)
  end)
end

local function open_terminal(cmd, source)
  vim.cmd('botright 15split')
  local win = vim.api.nvim_get_current_win()
  local buf = vim.api.nvim_create_buf(false, true)
  vim.api.nvim_win_set_buf(win, buf)
  state.win, state.buf, state.source = win, buf, source

  vim.fn.termopen(cmd, {
    on_exit = function()
      vim.schedule(function()
        -- Only tear down this REPL's own window/state; a replacement REPL may
        -- already be open by the time this one's job exits.
        if vim.api.nvim_win_is_valid(win) then
          pcall(vim.api.nvim_win_close, win, true)
        end
        if state.buf == buf then
          state.buf, state.win, state.source = nil, nil, nil
        end
      end)
    end,
  })
  vim.bo[buf].buflisted = false
  vim.cmd('startinsert')
end

-- Open an IPython REPL (falling back to plain `python -i` if IPython isn't
-- available and can't be installed) in a terminal split. When `source` (an
-- exercise's original .py) is given, its imports, provided helpers and tests
-- are preloaded; when `working` (the user's copy) is also given and parses,
-- the user's code is loaded on top. If a REPL for the same exercise is already
-- open, just focus it; if it's for a different exercise, replace it.
function M.open(source, working)
  if state.win and vim.api.nvim_win_is_valid(state.win) then
    if state.source == source then
      vim.api.nvim_set_current_win(state.win)
      vim.cmd('startinsert')
      return
    end
    local old_buf = state.buf
    pcall(vim.api.nvim_win_close, state.win, true)
    if old_buf and vim.api.nvim_buf_is_valid(old_buf) then
      pcall(vim.api.nvim_buf_delete, old_buf, { force = true })
    end
    state.buf, state.win, state.source = nil, nil, nil
  end

  local script = source and { bootstrap_path(), source, working } or {}
  local function start_ipython(python)
    open_terminal(vim.list_extend({ python, '-m', 'IPython', '-i' }, script), source)
  end
  local function start_plain(python)
    open_terminal(vim.list_extend({ python, '-i' }, script), source)
  end

  env.ensure(function(ok, python, err)
    if not ok then
      vim.notify('[optimus] cannot start REPL — ' .. (err or 'no usable python3 found'), vim.log.levels.ERROR)
      return
    end

    has_ipython(python, function(has)
      if has then
        start_ipython(python)
      elseif env.is_own_venv(python) then
        install_ipython(python, function(installed)
          if installed then
            start_ipython(python)
          else
            vim.notify('[optimus] could not install IPython — falling back to plain python REPL', vim.log.levels.WARN)
            start_plain(python)
          end
        end)
      else
        vim.notify(
          '[optimus] IPython not found in your system python — falling back to plain python REPL '
          .. '(pip install ipython for a nicer one)',
          vim.log.levels.WARN
        )
        start_plain(python)
      end
    end)
  end)
end

return M
