-- Floating window for exercise description + hints.

local M = {}

local state = { buf = nil, win = nil }

local function close_float()
  if state.win and vim.api.nvim_win_is_valid(state.win) then
    vim.api.nvim_win_close(state.win, true)
  end
  if state.buf and vim.api.nvim_buf_is_valid(state.buf) then
    vim.api.nvim_buf_delete(state.buf, { force = true })
  end
  state.buf = nil
  state.win = nil
end

local function wrap_into(lines, prefix, text, width)
  local words, line = vim.split(text, ' '), ''
  for _, w in ipairs(words) do
    if #line + #w + 1 > width and line ~= '' then
      table.insert(lines, prefix .. line)
      line = w
    else
      line = line == '' and w or (line .. ' ' .. w)
    end
  end
  if line ~= '' then table.insert(lines, prefix .. line) end
end

function M.show(exercise, idx, total, hints_shown)
  close_float()

  local lines = {}

  table.insert(lines, string.format('  Exercise %d / %d  —  %s', idx, total, exercise.title))
  table.insert(lines, '')
  wrap_into(lines, '  ', exercise.description or '', 46)
  table.insert(lines, '')

  if #exercise.hints > 0 then
    if hints_shown == 0 then
      table.insert(lines, string.format('  %d hint%s available  :OptimusHint',
        #exercise.hints, #exercise.hints == 1 and '' or 's'))
    else
      table.insert(lines, '  ─── Hints' .. string.rep('─', 35))
      for i = 1, hints_shown do
        local h = exercise.hints[i]
        if h then
          local sub = {}
          wrap_into(sub, '', h, 42)
          for j, l in ipairs(sub) do
            local marker = (j == 1) and (tostring(i) .. '  ') or '   '
            table.insert(lines, '  ' .. marker .. l)
          end
          table.insert(lines, '')
        end
      end
      local remaining = #exercise.hints - hints_shown
      if remaining > 0 then
        table.insert(lines, string.format('  %d more hint%s  :OptimusHint',
          remaining, remaining == 1 and '' or 's'))
      end
    end
    table.insert(lines, '')
  end

  table.insert(lines, '  :OptimusCheck   :OptimusNext')
  table.insert(lines, '  :OptimusReset   :OptimusHint')

  local width  = 50
  local height = math.min(#lines, vim.o.lines - 6)

  state.buf = vim.api.nvim_create_buf(false, true)
  vim.api.nvim_buf_set_lines(state.buf, 0, -1, false, lines)
  vim.bo[state.buf].modifiable = false

  state.win = vim.api.nvim_open_win(state.buf, false, {
    relative   = 'editor',
    row        = 1,
    col        = vim.o.columns - width - 2,
    width      = width,
    height     = height,
    style      = 'minimal',
    border     = 'rounded',
    title      = ' 🤖 optimus ',
    title_pos  = 'center',
    zindex     = 50,
  })

  vim.wo[state.win].wrap       = true
  vim.wo[state.win].winhl      = 'Normal:OptimusFloat,FloatBorder:OptimusBorder,FloatTitle:OptimusTitle'
  vim.wo[state.win].foldenable = false
end

function M.close()
  close_float()
end

function M.echo_result(ok, msg)
  if ok then
    vim.api.nvim_echo({ { ' ✓ ' .. msg .. ' — :OptimusNext to continue', 'OptimusSuccess' } }, true, {})
  else
    local first = (msg or ''):match('^[^\n]+') or msg or ''
    vim.api.nvim_echo({ { ' ✗ ' .. first, 'OptimusError' } }, true, {})
  end
end

function M.echo_checking()
  vim.api.nvim_echo({ { ' ⟳ checking… (the capstone trains a tiny model — this can take a little while)', 'Comment' } }, false, {})
end

return M
