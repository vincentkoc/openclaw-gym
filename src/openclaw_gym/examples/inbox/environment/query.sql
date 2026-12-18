SELECT id, subject
FROM messages
WHERE mailbox_id = ? AND unread = 1
ORDER BY received_at DESC
LIMIT 20;
