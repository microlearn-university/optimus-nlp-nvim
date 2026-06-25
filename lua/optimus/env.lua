-- Makes sure a Python with `torch` is available for exercises to run in.
--
-- torch is the one real setup hurdle for this plugin — it's a heavy
-- dependency, and `pip install torch` against a system Python frequently
-- fails in confusing ways (externally-managed-environment errors, wrong
-- pip, etc.). So: if the system Python already has torch, just use it.
-- Otherwise, create an isolated virtualenv under Neovim's data directory
-- and install torch into THAT — once, automatically, in the background —
-- and use it from then on. The user's system Python is never touched.

local M = {}

local state = {
  status  = 'unknown',  -- 'unknown' | 'checking' | 'installing' | 'ready' | 'failed'
  python  = nil,        -- python executable to run exercises with, once known
  error   = nil,
  waiters = {},
}

local function venv_dir()
  return vim.fn.stdpath('data') .. '/optimus-nvim/venv'
end

local function venv_python()
  for _, rel in ipairs({ '/bin/python3', '/Scripts/python.exe' }) do
    local p = venv_dir() .. rel
    if vim.fn.executable(p) == 1 then return p end
  end
  return nil
end

local function system_python()
  if vim.fn.executable('python3') == 1 then return 'python3' end
  if vim.fn.executable('python') == 1 then return 'python' end
  return nil
end

-- Run a command async, buffering combined output, calling on_done(code, lines).
local function run(cmd, on_done)
  local out = {}
  local function collect(_, data)
    for _, l in ipairs(data or {}) do
      if l ~= '' then table.insert(out, l) end
    end
  end
  local job_id = vim.fn.jobstart(cmd, {
    stdout_buffered = true,
    stderr_buffered = true,
    on_stdout = collect,
    on_stderr = collect,
    on_exit = function(_, code)
      vim.schedule(function() on_done(code, out) end)
    end,
  })
  if job_id <= 0 then
    vim.schedule(function() on_done(-1, { 'could not start ' .. (cmd[1] or '?') }) end)
  end
end

local function has_torch(python, on_done)
  run({ python, '-c', 'import torch' }, function(code) on_done(code == 0) end)
end

local function tail(out)
  return table.concat(out, ' '):gsub('%s+', ' '):sub(1, 200)
end

local function notify(msg, level)
  vim.notify('[optimus] ' .. msg, level or vim.log.levels.INFO)
end

local function finish(ok, python, err)
  state.status = ok and 'ready' or 'failed'
  state.python = python
  state.error  = err

  if ok then
    notify('Python environment ready — exercises will run with ' .. python)
  elseif python then
    notify(
      'could not prepare an isolated Python environment automatically (' .. (err or 'unknown error') .. '). '
      .. 'Falling back to ' .. python .. ' — if checks fail with "No module named torch", run: pip install torch',
      vim.log.levels.WARN
    )
  else
    notify(
      'no usable Python found (' .. (err or 'unknown error') .. ') — '
      .. 'install Python 3 and make sure python3 is on your PATH',
      vim.log.levels.WARN
    )
  end

  local waiters = state.waiters
  state.waiters = {}
  for _, cb in ipairs(waiters) do cb(ok, python, err) end
end

local function install_torch(python, fallback)
  state.status = 'installing'
  notify('installing torch into an isolated environment — this happens once and can take a few minutes…')
  run({ python, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', '--upgrade', 'pip' }, function()
    run({ python, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check', 'torch' }, function(code, out)
      if code == 0 then
        finish(true, python)
      else
        finish(false, fallback or python, 'pip install torch failed: ' .. tail(out))
      end
    end)
  end)
end

local function create_venv_and_install(sys_python)
  notify('setting up an isolated Python environment for exercises — this happens once…')
  run({ sys_python, '-m', 'venv', venv_dir() }, function(code, out)
    if code ~= 0 then
      finish(false, sys_python, 'failed to create virtualenv: ' .. tail(out))
      return
    end
    local vp = venv_python()
    if not vp then
      finish(false, sys_python, 'virtualenv was created but its python was not found inside it')
      return
    end
    install_torch(vp, sys_python)
  end)
end

-- Make sure a Python with `torch` is ready, then call callback(ok, python, err).
-- Safe to call repeatedly and from multiple places — only the first caller
-- triggers any work; everyone else queues behind it (or, once resolved,
-- gets the cached answer immediately).
function M.ensure(callback)
  if state.status == 'ready' or state.status == 'failed' then
    callback(state.status == 'ready', state.python, state.error)
    return
  end

  table.insert(state.waiters, callback)
  if state.status ~= 'unknown' then return end  -- setup already underway
  state.status = 'checking'

  -- 1. Our own venv already exists and has torch? Use it — nothing to do.
  local vp = venv_python()
  if vp then
    has_torch(vp, function(ok)
      if ok then finish(true, vp) else install_torch(vp, system_python()) end
    end)
    return
  end

  -- 2. Does the system Python already have torch? If so, use it directly —
  --    no sense forcing a multi-hundred-MB reinstall on someone who is
  --    already set up (this is exactly what the homework itself assumes).
  local sp = system_python()
  if not sp then
    finish(false, nil, 'python3 not found in PATH')
    return
  end
  has_torch(sp, function(ok)
    if ok then finish(true, sp) else create_venv_and_install(sp) end
  end)
end

-- Kick off preparation in the background without waiting on the result —
-- called when the user starts browsing exercises, so that by the time they
-- write their first attempt, setup is likely already underway or done.
function M.prefetch()
  M.ensure(function() end)
end

-- Exposed so callers (e.g. optimus.repl) can tell whether a resolved python
-- is our own isolated venv — safe to `pip install` into — or the user's
-- system python, which we never touch.
function M.is_own_venv(python)
  return python ~= nil and python:sub(1, #venv_dir()) == venv_dir()
end

return M
