-- An IPython REPL in a terminal split, running against the same Python
-- environment exercises are checked against (see optimus.env) — a scratch
-- space for poking at tensors without leaving Neovim.

local env = require('optimus.env')

local M = {}

local state = {
  buf = nil,
  win = nil,
}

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

local function open_terminal(cmd)
  vim.cmd('botright 15split')
  state.win = vim.api.nvim_get_current_win()
  state.buf = vim.api.nvim_create_buf(false, true)
  vim.api.nvim_win_set_buf(state.win, state.buf)

  vim.fn.termopen(cmd, {
    on_exit = function()
      vim.schedule(function()
        if state.win and vim.api.nvim_win_is_valid(state.win) then
          pcall(vim.api.nvim_win_close, state.win, true)
        end
        state.buf, state.win = nil, nil
      end)
    end,
  })
  vim.bo[state.buf].buflisted = false
  vim.cmd('startinsert')
end

-- Open an IPython REPL (falling back to plain `python -i` if IPython isn't
-- available and can't be installed) in a terminal split. If one is already
-- open, just focus it.
function M.open()
  if state.win and vim.api.nvim_win_is_valid(state.win) then
    vim.api.nvim_set_current_win(state.win)
    vim.cmd('startinsert')
    return
  end

  env.ensure(function(ok, python, err)
    if not ok then
      vim.notify('[optimus] cannot start REPL — ' .. (err or 'no usable python3 found'), vim.log.levels.ERROR)
      return
    end

    has_ipython(python, function(has)
      if has then
        open_terminal({ python, '-m', 'IPython' })
      elseif env.is_own_venv(python) then
        install_ipython(python, function(installed)
          if installed then
            open_terminal({ python, '-m', 'IPython' })
          else
            vim.notify('[optimus] could not install IPython — falling back to plain python REPL', vim.log.levels.WARN)
            open_terminal({ python, '-i' })
          end
        end)
      else
        vim.notify(
          '[optimus] IPython not found in your system python — falling back to plain python REPL '
          .. '(pip install ipython for a nicer one)',
          vim.log.levels.WARN
        )
        open_terminal({ python, '-i' })
      end
    end)
  end)
end

return M
