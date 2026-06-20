-- Async Python checker: run `python3 <exercise>.py`, which runs the
-- exercise's own unittest.main() block. Exit 0 = every test passed.
--
-- Most exercises finish in well under a second. The capstone (09) actually
-- trains a small Transformer and can take up to ~30s on a slow machine —
-- the timeout below is sized generously around that, not the common case.

local env = require('optimus.env')

local M = {}

local TIMEOUT_MS = 280000

-- Pull the final "SomeError: message" line out of a Python traceback, plus
-- the deepest frame that points back into the exercise file (for a single
-- inline diagnostic — tracebacks routinely run dozens of lines deep through
-- torch/unittest internals, which would be noise as diagnostics).
local function parse_output(lines, filepath)
  local msg_from_traceback = nil
  for i = #lines, 1, -1 do
    local l = lines[i]
    if l and (l:match('^%w[%w_.]*Error') or l:match('^%w[%w_.]*Exception') or l:match('^AssertionError')) then
      msg_from_traceback = l
      break
    end
  end

  local diags = {}
  local last_line_for_file = nil
  for _, l in ipairs(lines) do
    local line_no = l:match('File "' .. vim.pesc(filepath) .. '", line (%d+)')
    if line_no then last_line_for_file = tonumber(line_no) end
  end
  if last_line_for_file and msg_from_traceback then
    table.insert(diags, {
      lnum     = last_line_for_file - 1,
      col      = 0,
      severity = vim.diagnostic.severity.ERROR,
      message  = msg_from_traceback,
      source   = 'python',
    })
  end
  return diags, msg_from_traceback
end

-- unittest prints a final "OK" / "FAILED (...)" / "Ran N tests..." summary.
-- Used as a fallback when parse_output can't find a specific error line
-- (e.g. the test process crashed before unittest could report one).
local function summary_line(lines)
  for i = #lines, 1, -1 do
    local l = lines[i]
    if l and (l:match('^FAILED') or l:match('^OK$') or l:match('^Ran %d')) then
      return l
    end
  end
  return nil
end

-- Run the exercise at `filepath` and call callback(ok, diagnostics, message).
--
-- First makes sure a Python with `torch` is ready (see optimus.env) — on a
-- fresh install this may mean creating a virtualenv and installing torch
-- into it, which can take a few minutes the first time. Every check after
-- that resolves immediately against the cached environment.
function M.check(filepath, callback)
  env.ensure(function(_, py)
    if not py then
      callback(false, {}, 'no usable python3 found — install Python 3 and try again')
      return
    end

    local out = {}
    local done, timed_out = false, false

    local job_id = vim.fn.jobstart({ py, filepath }, {
      cwd             = vim.fn.fnamemodify(filepath, ':h'),
      stdout_buffered = true,
      stderr_buffered = true,
      on_stdout = function(_, data)
        for _, l in ipairs(data or {}) do
          if l ~= '' then table.insert(out, l) end
        end
      end,
      on_stderr = function(_, data)
        for _, l in ipairs(data or {}) do
          if l ~= '' then table.insert(out, l) end
        end
      end,
      on_exit = function(_, code)
        if done then return end
        done = true
        vim.schedule(function()
          if timed_out then
            callback(false, {}, 'timed out — possible infinite loop, or a stuck training run')
            return
          end
          if code == 0 then
            callback(true, {}, summary_line(out) or 'All tests pass!')
            return
          end
          local diags, tb_msg = parse_output(out, filepath)
          local msg = tb_msg or summary_line(out) or 'Tests failed'
          callback(false, diags, msg)
        end)
      end,
    })

    if job_id > 0 then
      vim.defer_fn(function()
        if done then return end
        timed_out = true
        pcall(vim.fn.jobstop, job_id)
      end, TIMEOUT_MS)
    else
      callback(false, {}, 'failed to start ' .. py)
    end
  end)
end

return M
