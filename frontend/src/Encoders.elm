module Encoders exposing (color, credentials, move, newSession, registration, savedSeat, simulations)

import Json.Encode as Encode exposing (Value)
import Types exposing (Color(..), Move, SavedSeat, SeatKind(..))


color : Color -> Value
color tile =
    Encode.string <|
        case tile of
            Blue ->
                "blue"

            Yellow ->
                "yellow"

            Red ->
                "red"

            Black ->
                "black"

            White ->
                "white"


nullableInt : Maybe Int -> Value
nullableInt =
    Maybe.map Encode.int >> Maybe.withDefault Encode.null


move : Move -> Value
move chosen =
    Encode.object
        [ ( "factory", nullableInt chosen.factory )
        , ( "color", color chosen.color )
        , ( "line", nullableInt chosen.line )
        ]


simulations : Int -> Value
simulations count =
    Encode.object [ ( "simulations", Encode.int count ) ]


seatKind : SeatKind -> Value
seatKind kind =
    Encode.string <|
        case kind of
            Human ->
                "human"

            Ai ->
                "ai"


newSession : List SeatKind -> Value
newSession seats =
    Encode.object [ ( "seats", Encode.list seatKind seats ) ]


savedSeat : SavedSeat -> Value
savedSeat seat =
    Encode.object
        [ ( "code", Encode.string seat.code )
        , ( "seat", Encode.int seat.seat )
        , ( "token", Encode.string seat.token )
        ]


credentials : { email : String, password : String } -> Value
credentials login =
    Encode.object
        [ ( "email", Encode.string login.email )
        , ( "password", Encode.string login.password )
        ]


registration : { email : String, username : String, password : String } -> Value
registration account =
    Encode.object
        [ ( "email", Encode.string account.email )
        , ( "username", Encode.string account.username )
        , ( "password", Encode.string account.password )
        ]
