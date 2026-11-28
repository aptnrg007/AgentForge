package store

import (
	"database/sql"
	"fmt"
)

// schemaVersion is the current schema, i.e. what schema.sql's CREATE
// TABLE statements already produce for a brand-new database. A DB
// created by an older binary needs migrations, below, to reach the same
// shape — schema.sql's CREATE TABLE IF NOT EXISTS is a no-op against a
// table that already exists, so it can't add a column to one.
const schemaVersion = 5

// migration adds a schema_version's worth of ALTER TABLE statements,
// applied to a database that predates it. A migration's Stmts must bring
// an already-schemaSQL'd-once database from Version-1 to Version — schema.sql
// itself only ever describes the current version, never an older one.
type migration struct {
	version int
	stmts   []string
	// apply, if set, runs after stmts for steps plain DDL can't express —
	// today only addColumnIfMissing, for a column schema.sql's CREATE
	// TABLE IF NOT EXISTS has already created on a database old enough
	// not to have had the table at all.
	apply func(db *sql.DB) error
}

// migrations is applied in order; every entry's version must be unique
// and increasing, checked once in TestMigrationsAreOrdered rather than on
// every Open.
var migrations = []migration{
	{
		version: 2,
		stmts: []string{
			`ALTER TABLE messages ADD COLUMN input_tokens INTEGER NOT NULL DEFAULT 0`,
			`ALTER TABLE messages ADD COLUMN output_tokens INTEGER NOT NULL DEFAULT 0`,
			`ALTER TABLE messages ADD COLUMN latency_ms INTEGER NOT NULL DEFAULT 0`,
			`ALTER TABLE tool_calls ADD COLUMN duration_ms INTEGER NOT NULL DEFAULT 0`,
		},
	},
	{
		// version 3 adds no columns — runs.state's "interrupted" value
		// (internal/runtime.StateInterrupted) needs no DDL at all: state
		// is a plain TEXT column with no CHECK constraint or enum table
		// (see schema.sql). This entry exists purely so an older binary
		// opening a database that already has interrupted runs in it gets
		// migrateSchema's clear "newer than this binary supports" error
		// instead of silently hot-looping: without a version bump, that
		// binary's Step would hit its unrecognized-state default case
		// (return the state unchanged) and Run would loop on it forever,
		// since its stop set predates this state too.
		version: 3,
		stmts:   nil,
	},
	{
		// version 4 adds the context_summaries table for
		// limits.context.on_overflow: compact. It needs no stmts here
		// for the same reason schema.sql alone can't add a column but
		// can add a table: schema.sql runs on every Open, and its
		// CREATE TABLE IF NOT EXISTS creates a table that doesn't exist
		// yet on an older database. The entry exists so an older binary
		// opening a database that may already hold summaries gets
		// migrateSchema's "newer than this binary supports" error.
		version: 4,
		stmts:   nil,
	},
	{
		// version 5 adds context_summaries' usage columns. Unlike
		// version 4's table, a column can't come from schema.sql alone on
		// a database that already has the table (a v4 one). But a
		// database older than v4 gets the table, already with these
		// columns, from schema.sql just before migrating — so a plain
		// ALTER would fail there with "duplicate column".
		version: 5,
		apply: func(db *sql.DB) error {
			for _, col := range []string{"input_tokens", "output_tokens", "latency_ms"} {
				if err := addColumnIfMissing(db, "context_summaries", col, "INTEGER NOT NULL DEFAULT 0"); err != nil {
					return err
				}
			}
			return nil
		},
	},
}

// addColumnIfMissing adds table.column with the given type/constraints
// unless the table already has it.
func addColumnIfMissing(db *sql.DB, table, column, ddl string) error {
	rows, err := db.Query("SELECT name FROM pragma_table_info(?)", table)
	if err != nil {
		return fmt.Errorf("store: inspect %s: %w", table, err)
	}
	found := false
	for rows.Next() {
		var name string
		if err := rows.Scan(&name); err != nil {
			rows.Close()
			return fmt.Errorf("store: inspect %s: %w", table, err)
		}
		if name == column {
			found = true
		}
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return fmt.Errorf("store: inspect %s: %w", table, err)
	}
	rows.Close()
	if found {
		return nil
	}
	if _, err := db.Exec(fmt.Sprintf("ALTER TABLE %s ADD COLUMN %s %s", table, column, ddl)); err != nil {
		return fmt.Errorf("store: add %s.%s: %w", table, column, err)
	}
	return nil
}

// migrateSchema brings db up to schemaVersion. schema.sql has already run
// by the time this is called, so a brand-new database (schema_version
// empty) is already in its final shape — schema_version just needs
// seeding, not migrating. An existing database instead steps through
// every migrations entry newer than its recorded version, in order.
func migrateSchema(db *sql.DB) error {
	var count int
	if err := db.QueryRow("SELECT COUNT(*) FROM schema_version").Scan(&count); err != nil {
		return fmt.Errorf("store: read schema_version: %w", err)
	}
	if count == 0 {
		if _, err := db.Exec("INSERT INTO schema_version (version) VALUES (?)", schemaVersion); err != nil {
			return fmt.Errorf("store: seed schema_version: %w", err)
		}
		return nil
	}

	var current int
	if err := db.QueryRow("SELECT version FROM schema_version").Scan(&current); err != nil {
		return fmt.Errorf("store: read schema_version: %w", err)
	}
	if current > schemaVersion {
		return fmt.Errorf("store: database schema version %d is newer than this binary supports (%d) — upgrade agentforge", current, schemaVersion)
	}
	if current == schemaVersion {
		return nil
	}

	for _, m := range migrations {
		if m.version <= current {
			continue
		}
		for _, stmt := range m.stmts {
			if _, err := db.Exec(stmt); err != nil {
				return fmt.Errorf("store: migrate to schema version %d: %w", m.version, err)
			}
		}
		if m.apply != nil {
			if err := m.apply(db); err != nil {
				return fmt.Errorf("store: migrate to schema version %d: %w", m.version, err)
			}
		}
		current = m.version
	}
	if current != schemaVersion {
		return fmt.Errorf("store: schema version %d after applying every migration, want %d — a migration is missing from internal/store/migrate.go", current, schemaVersion)
	}
	if _, err := db.Exec("UPDATE schema_version SET version = ?", schemaVersion); err != nil {
		return fmt.Errorf("store: update schema_version: %w", err)
	}
	return nil
}
