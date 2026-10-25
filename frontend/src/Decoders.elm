module Decoders exposing (account, aiTurn, analysis, authAnswer, color, game, move, savedSeat, seatGrant, sessionView)

import Json.Decode as Decode exposing (Decoder)
import Types exposing (AiTurn, Analysis, Cell, Color(..), Floor, Game, Line, Move, MoveAnalysis, Player, SavedSeat, SeatGrant, SeatKind(..), SeatView, SessionView)


required : String -> Decoder a -> Decoder (a -> b) -> Decoder b
required name decoder =
    Decode.map2 (|>) (Decode.field name decoder)


color : Decoder Color
color =
    Decode.string
        |> Decode.andThen
            (\name ->
                case name of
                    "blue" ->
                        Decode.succeed Blue

                    "yellow" ->
                        Decode.succeed Yellow

                    "red" ->
                        Decode.succeed Red

                    "black" ->
                        Decode.succeed Black

                    "white" ->
                        Decode.succeed White

                    _ ->
                        Decode.fail ("unknown color " ++ name)
            )


move : Decoder Move
move =
    Decode.succeed Move
        |> required "factory" (Decode.nullable Decode.int)
        |> required "color" color
        |> required "line" (Decode.nullable Decode.int)


line : Decoder Line
line =
    Decode.succeed Line
        |> required "capacity" Decode.int
        |> required "color" (Decode.nullable color)
        |> required "count" Decode.int


cell : Decoder Cell
cell =
    Decode.succeed Cell
        |> required "color" color
        |> required "filled" Decode.bool


floor : Decoder Floor
floor =
    Decode.succeed Floor
        |> required "firstPlayerToken" Decode.bool
        |> required "tiles" (Decode.list color)
        |> required "penalty" Decode.int


player : Decoder Player
player =
    Decode.succeed Player
        |> required "score" Decode.int
        |> required "lines" (Decode.list line)
        |> required "wall" (Decode.list cell)
        |> required "floor" floor


game : Decoder Game
game =
    Decode.succeed Game
        |> required "id" Decode.int
        |> required "round" Decode.int
        |> required "currentPlayer" Decode.int
        |> required "over" Decode.bool
        |> required "winner" (Decode.nullable Decode.int)
        |> required "factories" (Decode.list (Decode.list color))
        |> required "center" (Decode.list color)
        |> required "firstPlayerTokenInCenter" Decode.bool
        |> required "players" (Decode.list player)
        |> required "legalMoves" (Decode.list move)


moveAnalysis : Decoder MoveAnalysis
moveAnalysis =
    Decode.succeed MoveAnalysis
        |> required "move" move
        |> required "visits" Decode.int
        |> required "prior" Decode.float
        |> required "meanValue" Decode.float


analysis : Decoder Analysis
analysis =
    Decode.succeed Analysis
        |> required "value" Decode.float
        |> required "moves" (Decode.list moveAnalysis)


aiTurn : Decoder AiTurn
aiTurn =
    Decode.succeed AiTurn
        |> required "played" move
        |> required "analysis" analysis
        |> required "game" game


seatKind : Decoder SeatKind
seatKind =
    Decode.string
        |> Decode.andThen
            (\name ->
                case name of
                    "human" ->
                        Decode.succeed Human

                    "ai" ->
                        Decode.succeed Ai

                    _ ->
                        Decode.fail ("unknown seat kind " ++ name)
            )


seatView : Decoder SeatView
seatView =
    Decode.succeed SeatView
        |> required "kind" seatKind
        |> required "taken" Decode.bool
        |> required "ready" Decode.bool
        |> required "name" (Decode.nullable Decode.string)


{-| Name of the player logged in at eigenplay.
-}
account : Decoder String
account =
    Decode.field "username" Decode.string


{-| Name of the account a login or sign-up answers with.
-}
authAnswer : Decoder String
authAnswer =
    Decode.field "user" account


sessionView : Decoder SessionView
sessionView =
    Decode.succeed SessionView
        |> required "seats" (Decode.list seatView)
        |> required "game" (Decode.nullable game)
        |> required "version" Decode.int


seatGrant : Decoder SeatGrant
seatGrant =
    Decode.succeed SeatGrant
        |> required "code" Decode.string
        |> required "seat" Decode.int
        |> required "token" Decode.string
        |> required "session" sessionView


savedSeat : Decoder SavedSeat
savedSeat =
    Decode.succeed SavedSeat
        |> required "code" Decode.string
        |> required "seat" Decode.int
        |> required "token" Decode.string
