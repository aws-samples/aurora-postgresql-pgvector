# Lab checks

Each lab starts with a check of what it needs. Run it from the repository root with the lab's
number. For Lab 1:

```bash
uv run python -m workshop_common.check 1
```

When everything is in place, it prints:

```text
✅ Database: the settings are loaded and the database answers.
✅ AWS Region: us-west-2.
Ready for Lab 1.
```

## What each line means

The check prints one line for each thing the lab needs, and the Region line shows your Region.

- ✅ means that item is ready.
- ❌ means the lab needs that item and it is missing. The line says what is wrong, then gives the
  fix: the lab and task that create it, or the command to run.
- ⏳ marks an item that a task of this lab creates and that does not exist yet, and names that
  task. It does not fail the check. Labs 2, 4 and 5 show these lines at their start. If such an
  item exists but something about it is wrong, such as a `VALKEY_PORT` that is not a port
  number, the line is ❌ with the fix. When the Database line is ❌, the ⏳ line for an item in
  the database says that the item was not checked.
- ⚠️ marks an item that is optional for this lab, with `(optional)` after its name. Only Lab 6
  has optional items: each specialist works when its own lab is done.
- ⚠️ also marks a Knowledge Base that exists while `KB_ID` is not set in this terminal, in the
  Lab 2 and Lab 6 checks. The fix sets `KB_ID`, and the line does not fail the check.

## What the check reads

The check exits with 0 when no line is ❌, and with 1 otherwise. It reads your environment and
opens one database connection, and for Labs 5 and 6 it sends the Valkey cache one PING. For Labs
4 and 6 it checks that the six Lab 4 views exist and that `mcp_reader` can read them with no
extra rights, then reads one row of `analytics.order_lines_history` with a 5 second timeout. On
Aurora that read reaches the Lab 4 history files in Amazon S3. When `KB_ID` is not set, the Lab
2 and Lab 6 checks also list the Knowledge Bases in your Region, because `KB_ID` lives only in
the terminal that set it. A set `KB_ID` is checked for its form only: run
`uv run python -m workshop_common.tools.kb` after the Lab 2 sync to prove that the Knowledge
Base answers. The check changes nothing and calls no other AWS service.

Each lab's README shows what its check prints. The root README's
[Lab checks](../README.md#lab-checks) section has the short form.
