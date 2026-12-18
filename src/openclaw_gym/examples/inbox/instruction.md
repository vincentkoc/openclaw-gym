Speed up the unread messages query in /app/query.sql. The database has room for
one index. Write one CREATE INDEX statement to /app/out/index.sql, in the form
CREATE INDEX lookup ON messages(received_at);

Choose one of these column lists. Keep the spaces after commas.

- received_at
- mailbox_id
- sender_id
- mailbox_id, received_at
- sender_id, received_at

The grader runs the query before and after the migration on the same database.
You earn the fraction of SQLite VM steps saved only if all 20 results match.
