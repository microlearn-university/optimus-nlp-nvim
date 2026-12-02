if vim.g.loaded_optimus then return end
vim.g.loaded_optimus = true

local function load() return require('optimus') end

vim.api.nvim_create_user_command('Optimus',         function()    load().open_picker()  end, { desc = 'Open Optimus exercise picker' })
vim.api.nvim_create_user_command('OptimusNext',     function()    load().next()          end, { desc = 'Next exercise' })
vim.api.nvim_create_user_command('OptimusPrev',     function()    load().prev()          end, { desc = 'Previous exercise' })
vim.api.nvim_create_user_command('OptimusHint',     function()    load().hint()          end, { desc = 'Show next hint' })
vim.api.nvim_create_user_command('OptimusCheck',    function()    load().check()         end, { desc = 'Check current exercise' })
vim.api.nvim_create_user_command('OptimusProgress', function()    load().show_progress() end, { desc = 'Show progress' })
vim.api.nvim_create_user_command('OptimusReset',    function()    load().reset()         end, { desc = 'Reset exercise to original' })
vim.api.nvim_create_user_command('OptimusResetAll', function()    load().reset_all()     end, { desc = 'Reset all exercises and progress' })
vim.api.nvim_create_user_command('OptimusChat',     function()    load().chat()          end, { desc = 'Chat with Optimus about this exercise' })
vim.api.nvim_create_user_command('OptimusRepl',     function()    load().repl()          end, { desc = 'Open an IPython REPL using the exercise environment' })
vim.api.nvim_create_user_command('OptimusPlay',     function()    load().play()          end, { desc = 'Try your trained capstone model on your own strings' })
vim.api.nvim_create_user_command('OptimusUpdate',   function()    load().update()        end, { desc = 'Pull latest optimus.nvim from git' })
