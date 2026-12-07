// Formats SQL with libpg_query's deparser (Postgres's own parser; pretty print, 4-space indent, lists wrapped at
// 70 columns), one statement at a time. Comments between statements stay as written. A CREATE FUNCTION's
// arguments (and RETURNS TABLE columns) go one per line, each with the comments that followed it on its line
// (pgrx's Rust type), aligned in one column per statement; RETURNS, LANGUAGE and AS start lines, comments on the
// return type's and the language's lines staying there. Other comments inside a statement go above it, in order: the deparser would
// attach them to other nodes (a parameter has no location to attach to).
// `--tree` prints the parse tree and the comments instead (JSON), to check a format changed nothing else.
//   cc -I<libpg_query>/include scripts/sql-format.c <libpg_query>/lib/libpg_query.a -o sql-format
//   sql-format [--tree] [FILE]   (stdin without FILE)
#include <pg_query.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fail(const char *what, PgQueryError *error) {
    fprintf(stderr, "sql-format: %s: %s (at %d)\n", what, error->message, error->cursorpos);
    exit(1);
}

// Skips whitespace and comments; nested /* */ as Postgres reads them.
static size_t skip_comments(const char *s, size_t i, size_t end) {
    while (i < end) {
        if (strchr(" \t\r\n", s[i])) {
            i++;
        } else if (s[i] == '-' && s[i + 1] == '-') {
            while (i < end && s[i] != '\n') i++;
        } else if (s[i] == '/' && s[i + 1] == '*') {
            int depth = 0;
            do {
                if (s[i] == '/' && s[i + 1] == '*') depth++, i += 2;
                else if (s[i] == '*' && s[i + 1] == '/') depth--, i += 2;
                else i++;
            } while (depth > 0 && i < end);
        } else {
            break;
        }
    }
    return i;
}

static void put_json_string(const char *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') printf("\\%c", *s);
        else if ((unsigned char)*s < 0x20) printf("\\u%04x", *s);
        else putchar(*s);
    }
    putchar('"');
}

// Writes s[from, to) without the whitespace around it, then a newline.
static void put_trimmed(const char *s, size_t from, size_t to) {
    while (from < to && strchr(" \t\r\n", s[from])) from++;
    while (to > from && strchr(" \t\r\n", s[to - 1])) to--;
    if (to > from) printf("%.*s\n", (int)(to - from), s + from);
}

typedef struct {
    char *s;
    size_t len;
} Buf;

static void put(Buf *b, const char *s, size_t n) {
    b->s = realloc(b->s, b->len + n + 1);
    memcpy(b->s + b->len, s, n);
    b->s[b->len += n] = 0;
}

static int is_comment(PgQueryToken t) {
    return t == PG_QUERY_TOKEN_SQL_COMMENT || t == PG_QUERY_TOKEN_C_COMMENT;
}

// The first token from i that is no comment, or n.
static int next_code(const PgQueryScanToken *t, int n, int i) {
    while (i < n && is_comment(t[i].token)) i++;
    return i;
}

// From token i inside a list, the next top-level ',' or the ')' that closes the list (n if none).
static int arg_end(const PgQueryScanToken *t, int n, int i) {
    for (int depth = 0; i < n; i++) {
        if (t[i].token == PG_QUERY_TOKEN_ASCII_40) depth++;
        else if (t[i].token == PG_QUERY_TOKEN_ASCII_41 && depth-- == 0) return i;
        else if (t[i].token == PG_QUERY_TOKEN_ASCII_44 && depth == 0) return i;
    }
    return n;
}

// The ')' closing the '(' at token open (n if none).
static int list_end(const PgQueryScanToken *t, int n, int open) {
    int i = open;
    do i = arg_end(t, n, i + 1);
    while (i < n && t[i].token != PG_QUERY_TOKEN_ASCII_41);
    return i;
}

// The argument lists of a CREATE FUNCTION or PROCEDURE, as the tokens of their '(': the parameters and a RETURNS
// TABLE's columns. Returns how many, 0 for another statement.
static int arg_lists(const PgQueryScanToken *t, int n, int open[2]) {
    int i = next_code(t, n, 0);
    if (i == n || t[i].token != PG_QUERY_TOKEN_CREATE) return 0;
    i = next_code(t, n, i + 1);
    if (i < n && t[i].token == PG_QUERY_TOKEN_OR) i = next_code(t, n, next_code(t, n, i + 1) + 1);
    if (i == n || (t[i].token != PG_QUERY_TOKEN_FUNCTION && t[i].token != PG_QUERY_TOKEN_PROCEDURE)) return 0;
    while (i < n && t[i].token != PG_QUERY_TOKEN_ASCII_40) i++;
    if (i == n) return 0;
    open[0] = i;
    i = next_code(t, n, list_end(t, n, i) + 1);
    if (i == n || t[i].token != PG_QUERY_TOKEN_RETURNS) return 1;
    i = next_code(t, n, i + 1);
    if (i == n || t[i].token != PG_QUERY_TOKEN_TABLE) return 1;
    i = next_code(t, n, i + 1);
    if (i == n || t[i].token != PG_QUERY_TOKEN_ASCII_40) return 1;
    open[1] = i;
    return 2;
}

// How many arguments the list at token open has.
static int arg_count(const PgQueryScanToken *t, int n, int open) {
    int count = 0, i = open;
    if (next_code(t, n, open + 1) == list_end(t, n, open)) return 0;
    do i = arg_end(t, n, i + 1), count++;
    while (i < n && t[i].token != PG_QUERY_TOKEN_ASCII_41);
    return count;
}

typedef struct {
    Buf lead;  // comments on their own lines before the argument
    Buf trail; // comments after it on its line
} ArgNotes;

// Takes the comments of the list at token open of statement s (marking them in taken) and files them by
// argument.
static ArgNotes *list_notes(const char *s, const PgQueryScanToken *t, int n, int open, bool *taken) {
    int count = arg_count(t, n, open), close = list_end(t, n, open);
    ArgNotes *notes = calloc(count ? count : 1, sizeof(ArgNotes));
    if (count == 0) return notes;
    for (int i = open + 1, arg = 0, prev = open, depth = 0; i < close; i++) {
        if (!is_comment(t[i].token)) {
            if (t[i].token == PG_QUERY_TOKEN_ASCII_40) depth++;
            else if (t[i].token == PG_QUERY_TOKEN_ASCII_41) depth--;
            else if (t[i].token == PG_QUERY_TOKEN_ASCII_44 && depth == 0) arg++;
            prev = i;
            continue;
        }
        int line = t[i].start;
        while (line > 0 && s[line - 1] != '\n') line--;
        bool trailing = false;
        for (int c = line; c < t[i].start; c++) trailing |= !strchr(" \t\r", s[c]);
        Buf *into = trailing ? &notes[arg - (t[prev].token == PG_QUERY_TOKEN_ASCII_44)].trail : &notes[arg].lead;
        if (trailing && into->len) put(into, " ", 1);
        put(into, s + t[i].start, t[i].end - t[i].start);
        if (!trailing) put(into, "\n", 1);
        taken[i] = true;
    }
    return notes;
}

// The argument after token from (the list's '(' or a ','): its text is d[*a, *z). Returns the token ending it.
static int arg_text(const char *d, const PgQueryScanToken *t, int n, int from, size_t *a, size_t *z) {
    int to = arg_end(t, n, from + 1);
    *a = t[from].end, *z = t[to].start;
    while (*a < *z && strchr(" \t\r\n", d[*a])) ++*a;
    while (*z > *a && strchr(" \t\r\n", d[*z - 1])) --*z;
    return to;
}

// Takes the /* */ comments on the source line of the function's first top-level keyword (RETURNS or LANGUAGE)
// after its parameters, marking them in taken: pgrx's `RETURNS TEXT /* String */`, `LANGUAGE c /* Rust */`. None
// for RETURNS TABLE: its columns carry theirs.
static void clause_notes(const char *s, const PgQueryScanToken *t, int n, int open, PgQueryToken keyword, bool *taken,
                         Buf *into) {
    int k = list_end(t, n, open) + 1;
    for (int depth = 0; k < n; k++) {
        if (t[k].token == PG_QUERY_TOKEN_ASCII_40) depth++;
        else if (t[k].token == PG_QUERY_TOKEN_ASCII_41) depth--;
        else if (depth == 0 && t[k].token == keyword) break;
    }
    if (k == n || (keyword == PG_QUERY_TOKEN_RETURNS && t[next_code(t, n, k + 1)].token == PG_QUERY_TOKEN_TABLE))
        return;
    for (int c = k + 1; c < n && !memchr(s + t[k].end, '\n', t[c].start - t[k].end); c++) {
        if (t[c].token != PG_QUERY_TOKEN_C_COMMENT || taken[c]) continue;
        if (into->len) put(into, " ", 1);
        put(into, s + t[c].start, t[c].end - t[c].start);
        taken[c] = true;
    }
}

// Function d (freed) with a line break before each RETURNS, LANGUAGE and AS after its parameters, and the
// clause comments at the end of the first RETURNS line and the LANGUAGE line.
static char *break_clauses(char *d, const Buf *returns, const Buf *language) {
    PgQueryScanTokensResult scan = pg_query_scan_tokens(d);
    if (scan.error) fail("scan", scan.error);
    const PgQueryScanToken *t = scan.tokens;
    int n = scan.n_tokens, open[2];
    arg_lists(t, n, open);
    size_t line = t[open[0]].start, indent = 0;
    while (line > 0 && d[line - 1] != '\n') line--;
    while (d[line + indent] == ' ') indent++;
    char pad[indent + 1];
    memset(pad, ' ', indent + 1);
    pad[0] = '\n';
    Buf out = {0};
    size_t done = 0;
    const Buf *note = NULL;
    int n_returns = 0;
    for (int i = list_end(t, n, open[0]) + 1, depth = 0; i <= n; i++) {
        if (i < n && t[i].token == PG_QUERY_TOKEN_ASCII_40) depth++;
        else if (i < n && t[i].token == PG_QUERY_TOKEN_ASCII_41) depth--;
        else if (i == n || (depth == 0 && (t[i].token == PG_QUERY_TOKEN_RETURNS ||
                                           t[i].token == PG_QUERY_TOKEN_LANGUAGE || t[i].token == PG_QUERY_TOKEN_AS))) {
            size_t z = i < n ? t[i].start : strlen(d);
            while (z > done && strchr(" \t\r\n", d[z - 1])) z--;
            put(&out, d + done, z - done);
            if (note && note->len) {
                put(&out, " ", 1);
                put(&out, note->s, note->len);
            }
            if (i == n) break;
            put(&out, pad, indent + 1);
            done = t[i].start;
            note = t[i].token == PG_QUERY_TOKEN_LANGUAGE                      ? language
                   : t[i].token == PG_QUERY_TOKEN_RETURNS && n_returns++ == 0 ? returns
                                                                               : NULL;
        }
    }
    pg_query_free_scan_tokens_result(scan);
    free(d);
    return out.s;
}

// The deparsed function d with each argument of its lists on a line of its own, with its comments, and RETURNS,
// LANGUAGE and AS on new lines.
static char *lay_out_function(const char *d, ArgNotes *notes[2], const int counts[2], int lists,
                              const Buf *returns, const Buf *language) {
    PgQueryScanTokensResult scan = pg_query_scan_tokens(d);
    if (scan.error) fail("scan", scan.error);
    const PgQueryScanToken *t = scan.tokens;
    int n = scan.n_tokens, open[2];
    if (arg_lists(t, n, open) != lists) {
        fprintf(stderr, "sql-format: the deparsed statement has other argument lists: %.80s\n", d);
        exit(1);
    }
    // Trailing comments start one past the longest argument that has one, across the statement's lists.
    size_t indent[2] = {0}, column = 0;
    for (int j = 0; j < lists; j++) {
        if (arg_count(t, n, open[j]) != counts[j]) {
            fprintf(stderr, "sql-format: the deparsed statement has other arguments: %.80s\n", d);
            exit(1);
        }
        size_t line = t[open[j]].start;
        while (line > 0 && d[line - 1] != '\n') line--;
        while (d[line + indent[j]] == ' ') indent[j]++;
        for (int arg = 0, from = open[j], to; arg < counts[j]; arg++, from = to) {
            size_t a, z;
            to = arg_text(d, t, n, from, &a, &z);
            size_t width = indent[j] + 4 + z - a + (arg + 1 < counts[j]);
            if (notes[j][arg].trail.len && width > column) column = width;
        }
    }
    Buf out = {0};
    size_t done = 0;
    for (int j = 0; j < lists; j++) {
        if (counts[j] == 0) continue;
        char pad[indent[j] + 5];
        memset(pad, ' ', indent[j] + 5);
        pad[0] = '\n';
        put(&out, d + done, t[open[j]].end - done);
        for (int arg = 0, from = open[j], to; arg < counts[j]; arg++, from = to) {
            size_t a, z;
            to = arg_text(d, t, n, from, &a, &z);
            put(&out, pad, indent[j] + 5);
            for (char *c = notes[j][arg].lead.s, *nl; c && (nl = strchr(c, '\n')); c = nl + 1) {
                put(&out, c, nl - c);
                put(&out, pad, indent[j] + 5);
            }
            put(&out, d + a, z - a);
            size_t width = indent[j] + 4 + z - a;
            if (arg + 1 < counts[j]) put(&out, ",", 1), width++;
            if (notes[j][arg].trail.len) {
                for (; width <= column; width++) put(&out, " ", 1);
                put(&out, notes[j][arg].trail.s, notes[j][arg].trail.len);
            }
            if (arg + 1 == counts[j]) {
                put(&out, pad, indent[j] + 1);
                done = t[to].start;
            }
        }
    }
    put(&out, d + done, strlen(d + done));
    pg_query_free_scan_tokens_result(scan);
    return break_clauses(out.s, returns, language);
}

int main(int argc, char **argv) {
    int tree = argc > 1 && strcmp(argv[1], "--tree") == 0;
    const char *path = argc > 1 + tree ? argv[1 + tree] : NULL;
    FILE *in = path ? fopen(path, "rb") : stdin;
    if (!in) {
        perror(path);
        return 2;
    }
    size_t cap = 1 << 16, len = 0, n;
    char *sql = malloc(cap);
    while ((n = fread(sql + len, 1, cap - len - 1, in)) > 0)
        if ((len += n) == cap - 1) sql = realloc(sql, cap *= 2);
    sql[len] = 0;

    if (tree) {
        PgQueryParseResult parsed = pg_query_parse(sql);
        if (parsed.error) fail("parse", parsed.error);
        PgQueryDeparseCommentsResult comments = pg_query_deparse_comments_for_query(sql);
        if (comments.error) fail("comments", comments.error);
        printf("{\"tree\": %s, \"comments\": [", parsed.parse_tree);
        for (size_t c = 0; c < comments.comment_count; c++) {
            if (c > 0) printf(", ");
            put_json_string(comments.comments[c]->str);
        }
        puts("]}");
        return 0;
    }

    PgQuerySplitResult split = pg_query_split_with_parser(sql);
    if (split.error) fail("split", split.error);
    size_t done = 0;
    for (int k = 0; k < split.n_stmts; k++) {
        size_t start = split.stmts[k]->stmt_location, end = start + split.stmts[k]->stmt_len;
        size_t body = skip_comments(sql, start, end);
        if (k > 0) putchar('\n');
        put_trimmed(sql, done, body);
        char *stmt = strndup(sql + body, end - body);
        PgQueryProtobufParseResult parsed = pg_query_parse_protobuf(stmt);
        if (parsed.error) fail("parse", parsed.error);
        PgQueryScanTokensResult scan = pg_query_scan_tokens(stmt);
        if (scan.error) fail("scan", scan.error);
        bool *taken = calloc(scan.n_tokens + 1, sizeof(bool));
        int open[2], counts[2] = {0}, lists = arg_lists(scan.tokens, scan.n_tokens, open);
        ArgNotes *notes[2] = {0};
        for (int j = 0; j < lists; j++) {
            counts[j] = arg_count(scan.tokens, scan.n_tokens, open[j]);
            notes[j] = list_notes(stmt, scan.tokens, scan.n_tokens, open[j], taken);
        }
        Buf returns = {0}, language = {0};
        if (lists) {
            clause_notes(stmt, scan.tokens, scan.n_tokens, open[0], PG_QUERY_TOKEN_LANGUAGE, taken, &language);
            clause_notes(stmt, scan.tokens, scan.n_tokens, open[0], PG_QUERY_TOKEN_RETURNS, taken, &returns);
        }
        for (int i = 0; i < scan.n_tokens; i++)
            if (is_comment(scan.tokens[i].token) && !taken[i])
                printf("%.*s\n", scan.tokens[i].end - scan.tokens[i].start, stmt + scan.tokens[i].start);
        PostgresDeparseOpts opts = {
            .pretty_print = true,
            .indent_size = 4,
            .max_line_length = 70,
        };
        PgQueryDeparseResult out = pg_query_deparse_protobuf_opts(parsed.parse_tree, opts);
        if (out.error) fail("deparse", out.error);
        char *laid = lists ? lay_out_function(out.query, notes, counts, lists, &returns, &language) : strdup(out.query);
        printf("%s;\n", laid);
        free(laid);
        for (int j = 0; j < lists; j++) {
            for (int arg = 0; arg < counts[j]; arg++) free(notes[j][arg].lead.s), free(notes[j][arg].trail.s);
            free(notes[j]);
        }
        free(returns.s), free(language.s);
        free(taken);
        pg_query_free_scan_tokens_result(scan);
        pg_query_free_deparse_result(out);
        pg_query_free_protobuf_parse_result(parsed);
        free(stmt);
        done = end;
        if (done < len && sql[done] == ';') done++;
    }
    if (split.n_stmts > 0 && skip_comments(sql, done, len) > done) putchar('\n');
    put_trimmed(sql, done, len);
    pg_query_free_split_result(split);
    return 0;
}
